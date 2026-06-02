"""Training entrypoint for the learned two-hand interaction (motion) gesture classifier.

Trains one of the registered two-hand dynamic-gesture models (``dynamic_gru_two_hand`` /
``dynamic_transformer_two_hand``, built via :func:`src.models.base.build_model`) over two-hand
keypoint-sequence clips. The dataset is chosen at runtime: when ``--keypoints-jsonl`` points at an
extracted HOT3D two-hand keypoint file the model trains on the real participant ``train`` split
(:class:`~src.data.two_hand_keypoint_dataset.TwoHandKeypointDataset`) *concatenated with* a
procedural :class:`~src.data.two_hand_keypoint_dataset.SyntheticTwoHandGestureDataset` to bolster
the rare interaction verbs (HOT3D collapses ~6 classes to ``none`` without help). When no extracted
file exists it bootstraps purely on synthetic clips (no HOT3D extraction needed). Either way each
sample is ``{keypoint_clip: [seq_len, 84] float, label: int}`` (both hands' 21*2 keypoints) and the
model consumes batched clips ``[B, T, 84]`` to emit ``[B, num_two_hand_gesture_classes]`` logits.

The loop mirrors ``src.train_dynamic_gesture``: AMP (CUDA only), CUDA-API VRAM safety (per-process
cap + OOM-aware batch-size probe / mid-run halving), best-checkpoint saving in the shared
``{state_dict, config, model_name}`` format (so ``src.export_onnx`` can reconstruct the graph), and
a confusion-matrix report. Class imbalance is handled by either a balanced inverse-frequency
weighted cross-entropy (default) or a multiclass focal loss, selected by ``--loss``.

CLI::

    python3 -m src.train_two_hand_gesture --model dynamic_transformer_two_hand --epochs 15 \\
        --device cuda --output checkpoints/dynamic_transformer_two_hand/model.pt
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
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from src.contracts import NUM_TWO_HAND_INTERACTION_CLASSES, TWO_HAND_INTERACTION_CLASSES
from src.cuda_memory import (
    cap_cuda_memory,
    find_safe_batch_size,
    is_cuda_oom,
    release_cuda,
)
from src.data.dynamic_gesture_dataset import SAMPLE_KEY_KEYPOINT_CLIP, SAMPLE_KEY_LABEL
from src.data.two_hand_keypoint_dataset import (
    SyntheticTwoHandGestureDataset,
    TwoHandKeypointDataset,
)
from src.models import dynamic_gesture  # noqa: F401  (populate MODEL_REGISTRY via @register)
from src.models.base import ModelConfig, build_model

logger = logging.getLogger("src.train_two_hand_gesture")

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers in the body)                                                 #
# --------------------------------------------------------------------------------------------- #
TWO_HAND_MODEL_NAMES: tuple[str, ...] = (
    "dynamic_gru_two_hand",
    "dynamic_transformer_two_hand",
)
# Default to the transformer (per the frozen contract): it edges out the GRU on the longer-range
# two-hand interaction motions (zoom/rotate spans the whole clip).
DEFAULT_MODEL: str = "dynamic_transformer_two_hand"

DEFAULT_SEQ_LEN: int = 16
DEFAULT_NUM_SYNTHETIC: int = 20000
DEFAULT_KEYPOINTS_JSONL: str = "data/hot3d_two_hand_keypoints.jsonl"
DEFAULT_OUTPUT_TEMPLATE: str = "checkpoints/{model}/model.pt"

# Optimizer / loop defaults.
DEFAULT_EPOCHS: int = 15
DEFAULT_BATCH_SIZE: int = 64
DEFAULT_LR: float = 1e-3
DEFAULT_WEIGHT_DECAY: float = 1e-4
DEFAULT_VAL_FRACTION: float = 0.2

# The real participant-split dataset partitions internally via ``split=``; these are its names.
SPLIT_TRAIN: str = "train"
SPLIT_VAL: str = "val"

# When the real file is present we still mix in synthetic clips to bolster the rare interaction
# verbs. The synthetic count for that top-up is a fraction of ``--num-synthetic`` so the real data
# stays dominant rather than being swamped by the procedural bootstrap.
REAL_SYNTHETIC_MIX_FRACTION: float = 0.5

# Class-imbalance handling. ``balanced`` weights each class by inverse training frequency (HOT3D
# collapses the six interaction classes to ``none`` so it dominates without this).
CLASS_WEIGHTING_NONE: str = "none"
CLASS_WEIGHTING_BALANCED: str = "balanced"
CLASS_WEIGHTING_CHOICES: tuple[str, ...] = (CLASS_WEIGHTING_NONE, CLASS_WEIGHTING_BALANCED)
DEFAULT_CLASS_WEIGHTING: str = CLASS_WEIGHTING_BALANCED

# Loss selection. ``weighted_ce`` is the inverse-frequency cross-entropy; ``focal`` is the
# multiclass focal loss (down-weights easy/dominant ``none`` frames so the rare verbs get gradient).
LOSS_WEIGHTED_CE: str = "weighted_ce"
LOSS_FOCAL: str = "focal"
LOSS_CHOICES: tuple[str, ...] = (LOSS_WEIGHTED_CE, LOSS_FOCAL)
DEFAULT_LOSS: str = LOSS_WEIGHTED_CE

# Focal-loss focusing parameter; gamma==2 is the canonical value from Lin et al. (RetinaNet).
DEFAULT_FOCAL_GAMMA: float = 2.0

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
    """Build (train, val) datasets: real participant split (+ synthetic top-up) when present.

    When the extracted two-hand keypoint file is available the real dataset partitions itself by
    participant via ``split=``; the train split is then concatenated with a smaller
    :class:`SyntheticTwoHandGestureDataset` so the rare interaction verbs get extra coverage, while
    validation stays purely real and un-augmented so its top-1 / confusion numbers measure the true
    distribution. With no extracted file we bootstrap entirely on synthetic clips (train + a smaller
    un-augmented val). Training data is augmented when ``--augment`` is set (the default); the
    validation data is never augmented.
    """
    if TwoHandKeypointDataset.is_available(args.keypoints_jsonl):
        logger.info(
            "using real TwoHandKeypointDataset from %s (participant split, augment=%s)",
            args.keypoints_jsonl,
            args.augment,
        )
        real_train = TwoHandKeypointDataset(
            args.keypoints_jsonl,
            seq_len=args.seq_len,
            split=SPLIT_TRAIN,
            val_fraction=args.val_fraction,
            augment=args.augment,
        )
        val_dataset = TwoHandKeypointDataset(
            args.keypoints_jsonl,
            seq_len=args.seq_len,
            split=SPLIT_VAL,
            val_fraction=args.val_fraction,
            augment=False,
        )
        # Mix in synthetic clips to bolster the rare interaction classes the real split under-covers.
        synthetic_count = max(int(args.num_synthetic * REAL_SYNTHETIC_MIX_FRACTION), 1)
        synthetic_train = SyntheticTwoHandGestureDataset(
            num_samples=synthetic_count,
            seq_len=args.seq_len,
            seed=args.seed,
            augment=args.augment,
        )
        train_dataset: Dataset[dict[str, Tensor]] = ConcatDataset(
            [real_train, synthetic_train]
        )
        logger.info(
            "real train=%d + synthetic top-up=%d -> mixed train=%d; real val=%d",
            len(real_train),
            len(synthetic_train),
            len(train_dataset),  # type: ignore[arg-type]
            len(val_dataset),
        )
        return train_dataset, val_dataset

    logger.info(
        "no two-hand keypoints at --keypoints-jsonl=%s; bootstrapping on "
        "SyntheticTwoHandGestureDataset (num_synthetic=%d, augment=%s)",
        args.keypoints_jsonl,
        args.num_synthetic,
        args.augment,
    )
    train_synthetic = SyntheticTwoHandGestureDataset(
        num_samples=args.num_synthetic,
        seq_len=args.seq_len,
        seed=args.seed,
        augment=args.augment,
    )
    val_count = max(int(args.num_synthetic * args.val_fraction), 1)
    val_synthetic = SyntheticTwoHandGestureDataset(
        num_samples=val_count,
        seq_len=args.seq_len,
        seed=args.seed + args.num_synthetic,
        augment=False,
    )
    return train_synthetic, val_synthetic


@runtime_checkable
class _HasLabels(Protocol):
    """A dataset that can enumerate its integer class labels without materializing samples."""

    def labels(self) -> list[int]: ...


def _training_labels(dataset: Dataset[dict[str, Tensor]]) -> list[int]:
    """Return every training sample's integer label via each dataset's cheap ``labels()``.

    All project two-hand datasets implement :class:`_HasLabels`. The real path wraps the train data
    in a :class:`~torch.utils.data.ConcatDataset` (real split + synthetic top-up) and PyTorch's
    ``random_split`` would wrap a dataset in a :class:`~torch.utils.data.Subset`, so recurse through
    both wrappers down to the base ``labels()``. Class-weighting only ever runs on these datasets,
    so a dataset exposing neither ``labels()`` nor a known wrapper is a programming error.
    """
    if isinstance(dataset, ConcatDataset):
        labels: list[int] = []
        for component in dataset.datasets:
            labels.extend(_training_labels(component))
        return labels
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


class FocalLoss(nn.Module):
    """Multiclass focal loss (Lin et al., 2017): ``-(1 - p_t)^gamma * log(p_t)``.

    Down-weights easy, confidently-correct frames (the dominant ``none`` class) by the modulating
    factor ``(1 - p_t)^gamma`` so the rare two-hand interaction verbs keep contributing gradient
    even when ``none`` overwhelms the batch. Optional per-class ``weight`` (e.g. inverse frequency)
    multiplies the loss as the alpha term, composing with the focal modulation. Reduces by mean over
    the batch to match :class:`~torch.nn.CrossEntropyLoss`'s default reduction.
    """

    def __init__(self, gamma: float, weight: Tensor | None = None) -> None:
        super().__init__()
        self._gamma = gamma
        # Register as a buffer so it follows the module across ``.to(device)`` and is restored with
        # the module's state if ever checkpointed; ``None`` registers cleanly (no alpha weighting).
        self.register_buffer("_weight", weight)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        # logits: [B, num_classes], targets: [B] -> scalar mean focal loss
        """Mean multiclass focal loss over the batch."""
        # ``register_buffer`` types as ``Tensor | None`` for typing; narrow it explicitly so the
        # per-class alpha weights are passed to ``cross_entropy`` with the expected ``Tensor | None``.
        buffered = self._weight
        weight: Tensor | None = buffered if isinstance(buffered, Tensor) else None
        # Per-sample cross-entropy (no reduction): -log(p_t) for each example.
        cross_entropy = F.cross_entropy(logits, targets, weight=weight, reduction="none")  # [B]
        # p_t = exp(-CE) recovers the (alpha-free) probability of the true class for the modulator.
        log_probs = F.log_softmax(logits, dim=-1)  # [B, num_classes]
        true_log_prob = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)  # [B]
        prob_true = true_log_prob.exp()  # [B] == p_t
        focal_factor = (1.0 - prob_true).pow(self._gamma)  # [B]
        return (focal_factor * cross_entropy).mean()


def _build_criterion(
    args: argparse.Namespace,
    train_dataset: Dataset[dict[str, Tensor]],
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    """Build the selected loss, optionally with inverse-frequency class weights.

    ``--loss weighted_ce`` -> :class:`~torch.nn.CrossEntropyLoss`; ``--loss focal`` ->
    :class:`FocalLoss`. ``--class-weighting balanced`` adds inverse-frequency per-class weights to
    whichever loss is chosen (for focal these act as the alpha term, composing with the focal
    modulation).
    """
    weights: Tensor | None = None
    if args.class_weighting == CLASS_WEIGHTING_BALANCED:
        weights = _class_weights(_training_labels(train_dataset), num_classes).to(device)
        logger.info("class-weighting=balanced; per-class weights=%s", weights.tolist())

    if args.loss == LOSS_FOCAL:
        logger.info("loss=focal (gamma=%g)", args.focal_gamma)
        return FocalLoss(gamma=args.focal_gamma, weight=weights).to(device)
    logger.info("loss=weighted_ce")
    return nn.CrossEntropyLoss(weight=weights)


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
    """One training pass; returns the mean per-batch loss."""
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
        TWO_HAND_INTERACTION_CLASSES[class_index]: (
            float(per_class_correct[class_index].item())
            / max(int(per_class_total[class_index].item()), 1)
        )
        for class_index in range(len(TWO_HAND_INTERACTION_CLASSES))
    }
    report = {
        "classes": list(TWO_HAND_INTERACTION_CLASSES),
        "confusion_matrix": confusion.tolist(),
        "per_class_accuracy": per_class_accuracy,
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    logger.info("wrote two-hand-interaction confusion report -> %s", report_path)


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
    """Parse the two-hand-interaction-training CLI."""
    parser = argparse.ArgumentParser(
        description="Train the learned two-hand interaction (motion) gesture classifier."
    )
    parser.add_argument("--model", choices=TWO_HAND_MODEL_NAMES, default=DEFAULT_MODEL)
    parser.add_argument(
        "--keypoints-jsonl",
        type=str,
        default=DEFAULT_KEYPOINTS_JSONL,
        help="extracted HOT3D two-hand keypoint JSONL; if available trains on the real participant "
        "split (+ synthetic top-up), else bootstraps purely on synthetic clips",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--device", type=str, default=None, help="torch device (cpu/cuda)")
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--num-synthetic", type=int, default=DEFAULT_NUM_SYNTHETIC)
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="geometric augmentation of TRAIN data (default on); --no-augment disables it",
    )
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument(
        "--loss",
        choices=LOSS_CHOICES,
        default=DEFAULT_LOSS,
        help="loss: weighted_ce (inverse-frequency cross-entropy) or focal (gamma-focused)",
    )
    parser.add_argument(
        "--class-weighting",
        choices=CLASS_WEIGHTING_CHOICES,
        default=DEFAULT_CLASS_WEIGHTING,
        help="per-class weighting: balanced (inverse training frequency) or none",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=DEFAULT_FOCAL_GAMMA,
        help="focal-loss focusing parameter (only used when --loss focal)",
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
        num_two_hand_gesture_classes=NUM_TWO_HAND_INTERACTION_CLASSES,
    )

    # CUDA-API VRAM guarantee: hard-cap the process to a fraction of currently-free VRAM, then clear
    # any leftover cache so the cap reflects a clean baseline. No-ops on CPU.
    cap_cuda_memory(device)
    release_cuda(device)

    model = build_model(args.model, config).to(device)
    train_dataset, val_dataset = _build_datasets(args)

    criterion: nn.Module = _build_criterion(
        args, train_dataset, NUM_TWO_HAND_INTERACTION_CLASSES, device
    )
    optimizer: torch.optim.Optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = GradScaler(device=device.type, enabled=use_amp)

    pin_memory = device.type == "cuda"

    # Probe the largest safe batch size with the CUDA API: run ONE real forward+backward at the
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
        "loss=%s class_weighting=%s num_workers=%d",
        args.model, device, args.epochs, batch_size, args.lr, args.weight_decay, use_amp,
        args.seq_len, args.loss, args.class_weighting, args.num_workers,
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

    confusion = _accumulate_confusion(
        model, val_loader, device, NUM_TWO_HAND_INTERACTION_CLASSES
    )
    _write_confusion_report(
        confusion, Path(CONFUSION_REPORT_TEMPLATE.format(model=args.model))
    )

    # Release VRAM so a chained training driver does not accumulate device memory.
    release_cuda(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
