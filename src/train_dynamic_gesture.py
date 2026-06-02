"""Training entrypoint for the temporal dynamic (motion) gesture classifier.

Trains one of the registered dynamic-gesture models (``dynamic_gru`` / ``dynamic_transformer``,
built via :func:`src.models.base.build_model`) over keypoint-sequence clips. The dataset is chosen
at runtime: when ``--jester-dir`` points at a non-empty extracted-keypoint directory the model
trains on real Jester clips (:class:`~src.data.dynamic_gesture_dataset.JesterKeypointDataset`);
otherwise it bootstraps on the procedural
:class:`~src.data.dynamic_gesture_dataset.SyntheticDynamicGestureDataset` (no Jester download
needed). Either way each sample is ``{keypoint_clip: [seq_len, 42] float, label: int}`` and the
model consumes batched clips ``[B, T, 42]`` to emit ``[B, num_dynamic_gesture_classes]`` logits.

The loop mirrors ``src.train_gesture``: cross-entropy training, top-1 validation accuracy, AMP
(CUDA only), CUDA-API VRAM safety (per-process cap + OOM-aware batch-size probe), best-checkpoint
saving in the shared ``{state_dict, config, model_name}`` format, and a confusion-matrix report.

CLI::

    python3 -m src.train_dynamic_gesture --model dynamic_gru --epochs 10 --device cuda \\
        --output checkpoints/dynamic_gru/model.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import torch
from torch import Tensor, nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from src.contracts import DYNAMIC_GESTURE_CLASSES, NUM_DYNAMIC_GESTURE_CLASSES
from src.cuda_memory import (
    cap_cuda_memory,
    find_safe_batch_size,
    is_cuda_oom,
    release_cuda,
)
from src.data.dynamic_gesture_dataset import (
    SAMPLE_KEY_KEYPOINT_CLIP,
    SAMPLE_KEY_LABEL,
    JesterKeypointDataset,
    SyntheticDynamicGestureDataset,
)
from src.models import dynamic_gesture  # noqa: F401  (populate MODEL_REGISTRY via @register)
from src.models.base import ModelConfig, build_model

logger = logging.getLogger("src.train_dynamic_gesture")

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers in the body)                                                 #
# --------------------------------------------------------------------------------------------- #
DYNAMIC_MODEL_NAMES: tuple[str, ...] = ("dynamic_gru", "dynamic_transformer")

DEFAULT_SEQ_LEN: int = 16
DEFAULT_NUM_SYNTHETIC: int = 20000
DEFAULT_OUTPUT_TEMPLATE: str = "checkpoints/{model}/model.pt"

# Optimizer / loop defaults.
DEFAULT_EPOCHS: int = 10
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LR: float = 1e-3
DEFAULT_WEIGHT_DECAY: float = 1e-4
DEFAULT_VAL_FRACTION: float = 0.1

# Class-imbalance handling for the cross-entropy loss. ``balanced`` weights each class by inverse
# training frequency (Jester collapses ~15 classes to ``idle``, so it dominates without this).
CLASS_WEIGHTING_NONE: str = "none"
CLASS_WEIGHTING_BALANCED: str = "balanced"
CLASS_WEIGHTING_CHOICES: tuple[str, ...] = (CLASS_WEIGHTING_NONE, CLASS_WEIGHTING_BALANCED)
DEFAULT_CLASS_WEIGHTING: str = CLASS_WEIGHTING_BALANCED

# Reproducibility / loader defaults.
DEFAULT_SEED: int = 42
DEFAULT_NUM_WORKERS: int = 4
MIN_SAFE_BATCH_SIZE: int = 1

# Checkpoint payload keys (must match export_onnx.load_checkpoint's expectations).
CKPT_KEY_STATE_DICT: str = "state_dict"
CKPT_KEY_CONFIG: str = "config"
CKPT_KEY_MODEL_NAME: str = "model_name"

# Confusion-matrix report destination (model name interpolated at write time).
CONFUSION_REPORT_TEMPLATE: str = "logs/{model}_confusion.json"


def set_seed(seed: int) -> None:
    """Seed every RNG used in training so a run is reproducible. Called once in the entrypoint."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------------------------- #
# Datasets / loaders                                                                             #
# --------------------------------------------------------------------------------------------- #
def _build_datasets(
    args: argparse.Namespace,
) -> tuple[Dataset[dict[str, Tensor]], Dataset[dict[str, Tensor]]]:
    """Build (train, val) datasets: real Jester clips when present, else synthetic bootstrap.

    Training data is horizontal-flip augmented when ``--augment`` is set (the default) so the
    recognizer is chirality-correct for both hands; the validation split stays un-augmented so its
    top-1 / confusion numbers measure the un-mirrored distribution.
    """
    if args.jester_dir and JesterKeypointDataset.is_available(args.jester_dir):
        logger.info(
            "using JesterKeypointDataset from %s (augment=%s)", args.jester_dir, args.augment
        )
        train_full = JesterKeypointDataset(
            args.jester_dir, seq_len=args.seq_len, augment=args.augment
        )
        val_full = JesterKeypointDataset(args.jester_dir, seq_len=args.seq_len, augment=False)
        train_subset, _ = _split_dataset(train_full, args.val_fraction, args.seed)
        _, val_subset = _split_dataset(val_full, args.val_fraction, args.seed)
        return train_subset, val_subset

    logger.info(
        "no Jester keypoints at --jester-dir; bootstrapping on SyntheticDynamicGestureDataset "
        "(num_synthetic=%d, augment=%s)",
        args.num_synthetic,
        args.augment,
    )
    train_dataset = SyntheticDynamicGestureDataset(
        num_samples=args.num_synthetic, seq_len=args.seq_len, seed=args.seed, augment=args.augment
    )
    val_count = max(int(args.num_synthetic * args.val_fraction), 1)
    val_dataset = SyntheticDynamicGestureDataset(
        num_samples=val_count, seq_len=args.seq_len, seed=args.seed + args.num_synthetic
    )
    return train_dataset, val_dataset


def _split_dataset(
    dataset: Dataset[dict[str, Tensor]], val_fraction: float, seed: int
) -> tuple[Dataset[dict[str, Tensor]], Dataset[dict[str, Tensor]]]:
    """Deterministically split a dataset into (train, val) by ``val_fraction``."""
    total = len(dataset)  # type: ignore[arg-type]
    val_count = max(int(total * val_fraction), 1)
    train_count = max(total - val_count, 1)
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(dataset, [train_count, val_count], generator=generator)
    return train_subset, val_subset


@runtime_checkable
class _HasLabels(Protocol):
    """A dataset that can enumerate its integer class labels without materializing samples."""

    def labels(self) -> list[int]: ...


def _training_labels(dataset: Dataset[dict[str, Tensor]]) -> list[int]:
    """Return every training sample's integer label via the dataset's cheap ``labels()``.

    Both project datasets implement :class:`_HasLabels`. ``random_split`` wraps a dataset in a
    ``Subset``, so map the subset indices through the base dataset's ``labels()``. Class-weighting
    is only ever applied to these datasets, so an unsupported dataset is a programming error.
    """
    if isinstance(dataset, Subset):
        base = dataset.dataset
        if isinstance(base, _HasLabels):
            base_labels = base.labels()
            return [int(base_labels[index]) for index in dataset.indices]
    if isinstance(dataset, _HasLabels):
        return [int(label) for label in dataset.labels()]
    raise TypeError(
        f"class-weighting needs a dataset exposing labels(); got {type(dataset).__name__}"
    )


def _class_weights(labels: list[int], num_classes: int) -> Tensor:
    """Inverse-frequency class weights over ``labels``; classes absent from the split get weight 0.

    ``weight_c = total / (num_present_classes * count_c)`` so present classes average ~1 and a rare
    class is up-weighted in proportion to how rare it is. Zero-count classes get 0 (no samples to
    learn from), avoiding a divide-by-zero / ``inf`` weight.
    """
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for label in labels:
        counts[label] += 1.0
    present = counts > 0
    num_present = int(present.sum().item())
    total = float(counts.sum().item())
    weights = torch.zeros(num_classes, dtype=torch.float32)
    if num_present > 0 and total > 0.0:
        weights[present] = total / (num_present * counts[present])
    return weights


def _build_criterion(
    weighting: str,
    train_dataset: Dataset[dict[str, Tensor]],
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    """Build the cross-entropy criterion, optionally with inverse-frequency class weights."""
    if weighting == CLASS_WEIGHTING_BALANCED:
        weights = _class_weights(_training_labels(train_dataset), num_classes).to(device)
        logger.info("class-weighting=balanced; per-class weights=%s", weights.tolist())
        return nn.CrossEntropyLoss(weight=weights)
    return nn.CrossEntropyLoss()


def _build_loader(
    dataset: Dataset[dict[str, Tensor]],
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    *,
    shuffle: bool,
) -> DataLoader[dict[str, Tensor]]:
    """Build a DataLoader, including ``persistent_workers`` only when workers are forked."""
    loader_kwargs: dict[str, object] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": False,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    return DataLoader(dataset, **loader_kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------- #
# Train / validate one epoch                                                                      #
# --------------------------------------------------------------------------------------------- #
def _run_train_epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, Tensor]],
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> float:
    """One training pass; returns the mean per-batch cross-entropy loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    for batch in loader:
        clip = batch[SAMPLE_KEY_KEYPOINT_CLIP].to(device, non_blocking=True)
        labels = batch[SAMPLE_KEY_LABEL].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp):
            logits = model(clip)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.detach().item()
        num_batches += 1
    return total_loss / max(num_batches, 1)


def _run_validation(
    model: nn.Module,
    loader: DataLoader[dict[str, Tensor]],
    device: torch.device,
) -> float:
    """One validation pass; returns top-1 accuracy in ``[0, 1]``."""
    model.eval()
    num_correct = 0
    num_total = 0
    with torch.inference_mode():
        for batch in loader:
            clip = batch[SAMPLE_KEY_KEYPOINT_CLIP].to(device, non_blocking=True)
            labels = batch[SAMPLE_KEY_LABEL].to(device, non_blocking=True)
            predictions = model(clip).argmax(dim=-1)
            num_correct += int((predictions == labels).sum().item())
            num_total += labels.numel()
    return num_correct / max(num_total, 1)


def _accumulate_confusion(
    model: nn.Module,
    loader: DataLoader[dict[str, Tensor]],
    device: torch.device,
    num_classes: int,
) -> Tensor:
    """Accumulate a ``[num_classes, num_classes]`` confusion matrix (rows=true, cols=pred)."""
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            clip = batch[SAMPLE_KEY_KEYPOINT_CLIP].to(device, non_blocking=True)
            labels = batch[SAMPLE_KEY_LABEL].to(device, non_blocking=True)
            predictions = model(clip).argmax(dim=-1)
            flat_index = labels * num_classes + predictions
            counts = torch.bincount(flat_index.cpu(), minlength=num_classes * num_classes)
            confusion += counts.reshape(num_classes, num_classes)
    return confusion


def _write_confusion_report(confusion: Tensor, report_path: Path) -> None:
    """Write the confusion matrix + per-class accuracy to ``report_path`` as JSON."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    per_class_total = confusion.sum(dim=1)
    per_class_correct = confusion.diagonal()
    per_class_accuracy = {
        DYNAMIC_GESTURE_CLASSES[class_index]: (
            float(per_class_correct[class_index].item())
            / max(int(per_class_total[class_index].item()), 1)
        )
        for class_index in range(len(DYNAMIC_GESTURE_CLASSES))
    }
    report = {
        "classes": list(DYNAMIC_GESTURE_CLASSES),
        "confusion_matrix": confusion.tolist(),
        "per_class_accuracy": per_class_accuracy,
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    logger.info("wrote dynamic-gesture confusion report -> %s", report_path)


# --------------------------------------------------------------------------------------------- #
# Checkpointing                                                                                   #
# --------------------------------------------------------------------------------------------- #
def _save_checkpoint(
    model: nn.Module,
    config: ModelConfig,
    model_name: str,
    checkpoint_path: Path,
) -> None:
    """Save state dict + serialized config so ``export_onnx.py`` can reconstruct the graph."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        CKPT_KEY_STATE_DICT: model.state_dict(),
        CKPT_KEY_CONFIG: dataclasses.asdict(config),
        CKPT_KEY_MODEL_NAME: model_name,
    }
    torch.save(payload, checkpoint_path)


# --------------------------------------------------------------------------------------------- #
# CLI                                                                                            #
# --------------------------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the dynamic-gesture-training CLI."""
    parser = argparse.ArgumentParser(
        description="Train the temporal dynamic (motion) gesture classifier."
    )
    parser.add_argument("--model", choices=DYNAMIC_MODEL_NAMES, default=DYNAMIC_MODEL_NAMES[0])
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--device", type=str, default=None, help="torch device (cpu/cuda)")
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument(
        "--jester-dir",
        type=str,
        default=None,
        help="extracted Jester keypoint dir; if non-empty trains on real clips, else synthetic",
    )
    parser.add_argument("--num-synthetic", type=int, default=DEFAULT_NUM_SYNTHETIC)
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="horizontal-flip (chirality) + geometric augmentation of TRAIN data (default on); "
        "--no-augment disables it. Fixes the left-hand 'wrong direction' zoom/swipe failure",
    )
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument(
        "--class-weighting",
        choices=CLASS_WEIGHTING_CHOICES,
        default=DEFAULT_CLASS_WEIGHTING,
        help="cross-entropy class weighting: balanced (inverse training frequency) or none",
    )
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="checkpoint path; defaults to checkpoints/<model>/model.pt",
    )
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--amp",
        action="store_true",
        help="enable CUDA AMP (autocast + GradScaler); ignored on CPU",
    )
    return parser.parse_args(argv)


def _resolve_device(device_arg: str | None) -> torch.device:
    """Resolve the training device: explicit ``--device``, else CUDA when available, else CPU."""
    if device_arg is not None:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_output_path(output_arg: str | None, model_name: str) -> Path:
    """Resolve the checkpoint path, defaulting to ``checkpoints/<model>/model.pt``."""
    if output_arg is not None:
        return Path(output_arg)
    return Path(DEFAULT_OUTPUT_TEMPLATE.format(model=model_name))


# --------------------------------------------------------------------------------------------- #
# Entrypoint                                                                                      #
# --------------------------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """Wire config, data, model, optimizer and the train/val loop; checkpoint the best epoch."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args(argv)
    set_seed(args.seed)

    device = _resolve_device(args.device)
    use_amp = bool(args.amp) and device.type == "cuda"

    config = ModelConfig(
        seq_len=args.seq_len,
        num_dynamic_gesture_classes=NUM_DYNAMIC_GESTURE_CLASSES,
    )

    # CUDA-API VRAM guarantee: hard-cap the process to a fraction of currently-free VRAM, then clear
    # any leftover cache so the cap reflects a clean baseline. No-ops on CPU.
    cap_cuda_memory(device)
    release_cuda(device)

    model = build_model(args.model, config).to(device)
    train_dataset, val_dataset = _build_datasets(args)

    criterion: nn.Module = _build_criterion(
        args.class_weighting, train_dataset, NUM_DYNAMIC_GESTURE_CLASSES, device
    )
    optimizer: torch.optim.Optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = GradScaler(device=device.type, enabled=use_amp)

    pin_memory = device.type == "cuda"

    # Probe the largest safe batch size with the CUDA API: run ONE real CE forward+backward at the
    # trial batch size and halve on OOM until it fits. On CPU the single tiny step simply succeeds.
    def _try_train_step(trial_batch_size: int) -> None:
        probe_loader = _build_loader(
            train_dataset, trial_batch_size, num_workers=0, pin_memory=False, shuffle=True
        )
        probe_batch = next(iter(probe_loader))
        clip = probe_batch[SAMPLE_KEY_KEYPOINT_CLIP].to(device, non_blocking=True)
        labels = probe_batch[SAMPLE_KEY_LABEL].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp):
            loss = criterion(model(clip), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    batch_size = find_safe_batch_size(
        _try_train_step, start_batch_size=args.batch_size, min_batch_size=MIN_SAFE_BATCH_SIZE
    )
    optimizer.zero_grad(set_to_none=True)
    release_cuda(device)

    train_loader = _build_loader(
        train_dataset, batch_size, args.num_workers, pin_memory, shuffle=True
    )
    val_loader = _build_loader(
        val_dataset, batch_size, args.num_workers, pin_memory, shuffle=False
    )

    checkpoint_path = _resolve_output_path(args.output, args.model)
    logger.info(
        "training %s device=%s epochs=%d batch_size=%d lr=%g weight_decay=%g amp=%s seq_len=%d "
        "num_workers=%d",
        args.model, device, args.epochs, batch_size, args.lr, args.weight_decay, use_amp,
        args.seq_len, args.num_workers,
    )
    logger.info(
        "train samples=%d val samples=%d",
        len(train_dataset),  # type: ignore[arg-type]
        len(val_dataset),  # type: ignore[arg-type]
    )

    best_val_accuracy = -1.0
    epoch = 0
    while epoch < args.epochs:
        try:
            train_loss = _run_train_epoch(
                model, train_loader, optimizer, scaler, criterion, device, use_amp
            )
        except Exception as exc:  # non-OOM re-raised; OOM is recovered by halving the batch
            if not is_cuda_oom(exc):
                raise
            release_cuda(device)
            if batch_size <= MIN_SAFE_BATCH_SIZE:
                logger.error(
                    "OOM at batch_size=%d (floor) during epoch %d; cannot recover",
                    batch_size, epoch + 1,
                )
                raise
            batch_size = max(batch_size // 2, MIN_SAFE_BATCH_SIZE)
            logger.warning(
                "CUDA OOM mid-run; halving batch_size to %d, rebuilding loaders, retrying epoch %d",
                batch_size, epoch + 1,
            )
            train_loader = _build_loader(
                train_dataset, batch_size, args.num_workers, pin_memory, shuffle=True
            )
            val_loader = _build_loader(
                val_dataset, batch_size, args.num_workers, pin_memory, shuffle=False
            )
            continue  # retry the SAME epoch at the reduced batch size

        val_accuracy = _run_validation(model, val_loader, device)
        logger.info(
            "epoch %d/%d | train_loss=%.5f | val_top1=%.4f",
            epoch + 1, args.epochs, train_loss, val_accuracy,
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            _save_checkpoint(model, config, args.model, checkpoint_path)
            logger.info(
                "saved best checkpoint -> %s (val_top1=%.4f)", checkpoint_path, val_accuracy
            )
        epoch += 1

    # Guarantee a checkpoint exists even if validation never improved (e.g. empty val set).
    if not checkpoint_path.is_file():
        _save_checkpoint(model, config, args.model, checkpoint_path)
        logger.info("saved final checkpoint -> %s", checkpoint_path)

    confusion = _accumulate_confusion(model, val_loader, device, NUM_DYNAMIC_GESTURE_CLASSES)
    _write_confusion_report(
        confusion, Path(CONFUSION_REPORT_TEMPLATE.format(model=args.model))
    )

    # Release VRAM so a chained training driver does not accumulate device memory.
    release_cuda(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
