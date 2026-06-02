"""Training entrypoint for the HaGRID hand-gesture classifier (``gesture_cnn``).

Wires the registered gesture model (``src.models.gesture`` -> ``GestureClassifier``, built via
:func:`src.models.base.build_model`) and the HaGRID dataset
(``src.data.hagrid_dataset.HagridGestureDataset``) into an argparse-driven supervised-classification
loop: cross-entropy training, top-1 validation accuracy, AMP (CUDA only), CUDA-API VRAM safety
(per-process cap + OOM-aware batch-size probe), best-checkpoint saving, and a final per-class /
confusion-matrix report.

The saved checkpoint mirrors ``train.py``'s format — ``{state_dict, config, model_name}`` with the
config serialized via :func:`dataclasses.asdict` — so ``export_onnx.py`` (``--model gesture_cnn``)
can reconstruct the exact graph for ONNX export.

The dataset yields single-crop samples ``{crop: [C, H, W] float in [0, 1], label: int}``; the model
consumes them batched as ``[B, C, H, W]`` and emits ``[B, num_gesture_classes]`` logits.

CLI::

    python3 -m src.train_gesture --epochs 10 --batch-size 64 --device cuda \\
        --output checkpoints/gesture_cnn/model.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from src.contracts import GESTURE_CLASSES, NUM_GESTURE_CLASSES
from src.cuda_memory import (
    cap_cuda_memory,
    find_safe_batch_size,
    is_cuda_oom,
    release_cuda,
)
from src.data.hagrid_dataset import SAMPLE_KEY_LABEL, HagridGestureDataset
from src.data.hot3d_dataset import SAMPLE_KEY_CROP
from src.models import gesture  # noqa: F401  (populate MODEL_REGISTRY via @register)
from src.models.base import ModelConfig, build_model

logger = logging.getLogger("src.train_gesture")

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers in the body)                                                 #
# --------------------------------------------------------------------------------------------- #
GESTURE_MODEL_NAME: str = "gesture_cnn"

# Defaults for the HaGRID sample-500k-384p layout shipped by handgesture-setup.
DEFAULT_ANNOTATIONS_DIR: str = "data/hagrid/hagrid-sample-500k-384p/ann_train_val"
DEFAULT_IMAGES_DIR: str = "data/hagrid/hagrid-sample-500k-384p/hagrid_500k"
DEFAULT_OUTPUT: str = "checkpoints/gesture_cnn/model.pt"
DEFAULT_BACKBONE: str = "mobilenet_v3_large"  # pretrained ImageNet trunk by default
DEFAULT_FEAT_DIM: int = 512

# Optimizer / loop defaults.
DEFAULT_EPOCHS: int = 10
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LR: float = 1e-3
DEFAULT_WEIGHT_DECAY: float = 1e-4
DEFAULT_VAL_FRACTION: float = 0.1

# Reproducibility / loader defaults.
DEFAULT_SEED: int = 42
DEFAULT_NUM_WORKERS: int = 4
MIN_SAFE_BATCH_SIZE: int = 1

# Checkpoint payload keys (must match export_onnx.load_checkpoint's expectations).
CKPT_KEY_STATE_DICT: str = "state_dict"
CKPT_KEY_CONFIG: str = "config"
CKPT_KEY_MODEL_NAME: str = "model_name"

# Confusion-matrix report destination.
CONFUSION_REPORT_PATH: str = "logs/gesture_confusion.json"


# --------------------------------------------------------------------------------------------- #
# Reproducibility                                                                                #
# --------------------------------------------------------------------------------------------- #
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
    """Build the (train, val) HaGRID datasets from the annotation / image directories."""
    train_dataset = HagridGestureDataset(
        annotations_dir=args.annotations_dir,
        images_dir=args.images_dir,
        split="train",
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    val_dataset = HagridGestureDataset(
        annotations_dir=args.annotations_dir,
        images_dir=args.images_dir,
        split="val",
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    if args.max_samples is not None:
        train_dataset = _SubsetDataset(train_dataset, args.max_samples)
        val_dataset = _SubsetDataset(val_dataset, args.max_samples)
    return train_dataset, val_dataset


class _SubsetDataset(Dataset[dict[str, Tensor]]):
    """First-``limit`` deterministic head of a base dataset (a quick-run cap for ``--max-samples``).

    A contiguous head (not a random subset) keeps the cap reproducible without depending on the base
    dataset's internal ordering or an extra RNG draw.
    """

    def __init__(self, base: Dataset[dict[str, Tensor]], limit: int) -> None:
        if limit < 1:
            raise ValueError(f"max_samples must be >= 1; got {limit}")
        self._base = base
        self._length = min(limit, len(cast("list[object]", base)))

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        if not 0 <= index < self._length:
            raise IndexError(f"index {index} out of range for {self._length} capped samples")
        return self._base[index]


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
        crop = batch[SAMPLE_KEY_CROP].to(device, non_blocking=True)
        labels = batch[SAMPLE_KEY_LABEL].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp):
            logits = model(crop)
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
            crop = batch[SAMPLE_KEY_CROP].to(device, non_blocking=True)
            labels = batch[SAMPLE_KEY_LABEL].to(device, non_blocking=True)
            predictions = model(crop).argmax(dim=-1)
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
            crop = batch[SAMPLE_KEY_CROP].to(device, non_blocking=True)
            labels = batch[SAMPLE_KEY_LABEL].to(device, non_blocking=True)
            predictions = model(crop).argmax(dim=-1)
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
        GESTURE_CLASSES[class_index]: (
            float(per_class_correct[class_index].item())
            / max(int(per_class_total[class_index].item()), 1)
        )
        for class_index in range(len(GESTURE_CLASSES))
    }
    report = {
        "classes": list(GESTURE_CLASSES),
        "confusion_matrix": confusion.tolist(),
        "per_class_accuracy": per_class_accuracy,
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    logger.info("wrote gesture confusion report -> %s", report_path)


# --------------------------------------------------------------------------------------------- #
# Checkpointing                                                                                   #
# --------------------------------------------------------------------------------------------- #
def _save_checkpoint(
    model: nn.Module,
    config: ModelConfig,
    checkpoint_path: Path,
) -> None:
    """Save state dict + serialized config so ``export_onnx.py`` can reconstruct the graph."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        CKPT_KEY_STATE_DICT: model.state_dict(),
        CKPT_KEY_CONFIG: dataclasses.asdict(config),
        CKPT_KEY_MODEL_NAME: GESTURE_MODEL_NAME,
    }
    torch.save(payload, checkpoint_path)


# --------------------------------------------------------------------------------------------- #
# CLI                                                                                            #
# --------------------------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the gesture-training CLI."""
    parser = argparse.ArgumentParser(description="Train the HaGRID hand-gesture classifier.")
    parser.add_argument("--annotations-dir", type=str, default=DEFAULT_ANNOTATIONS_DIR)
    parser.add_argument("--images-dir", type=str, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--device", type=str, default=None, help="torch device (cpu/cuda)")
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="optional cap on train/val sample count for quick runs",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=DEFAULT_BACKBONE,
        help="per-frame feature backbone (default: pretrained mobilenet_v3_large)",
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
        backbone=args.backbone,
        feat_dim=DEFAULT_FEAT_DIM,
        num_gesture_classes=NUM_GESTURE_CLASSES,
    )

    # CUDA-API VRAM guarantee: hard-cap the process to a fraction of currently-free VRAM, then clear
    # any leftover cache so the cap reflects a clean baseline. No-ops on CPU.
    cap_cuda_memory(device)
    release_cuda(device)

    model = build_model(GESTURE_MODEL_NAME, config).to(device)
    train_dataset, val_dataset = _build_datasets(args)

    criterion: nn.Module = nn.CrossEntropyLoss()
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
        crop = probe_batch[SAMPLE_KEY_CROP].to(device, non_blocking=True)
        labels = probe_batch[SAMPLE_KEY_LABEL].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp):
            loss = criterion(model(crop), labels)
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

    checkpoint_path = Path(args.output)
    logger.info(
        "training gesture_cnn device=%s epochs=%d batch_size=%d lr=%g weight_decay=%g amp=%s "
        "backbone=%s num_workers=%d",
        device, args.epochs, batch_size, args.lr, args.weight_decay, use_amp, args.backbone,
        args.num_workers,
    )
    logger.info("train samples=%d val samples=%d", len(train_dataset), len(val_dataset))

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
            _save_checkpoint(model, config, checkpoint_path)
            logger.info(
                "saved best checkpoint -> %s (val_top1=%.4f)", checkpoint_path, val_accuracy
            )
        epoch += 1

    # Guarantee a checkpoint exists even if validation never improved (e.g. empty val set).
    if not checkpoint_path.is_file():
        _save_checkpoint(model, config, checkpoint_path)
        logger.info("saved final checkpoint -> %s", checkpoint_path)

    confusion = _accumulate_confusion(model, val_loader, device, NUM_GESTURE_CLASSES)
    _write_confusion_report(confusion, Path(CONFUSION_REPORT_PATH))

    # Release VRAM so a chained training driver does not accumulate device memory.
    release_cuda(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
