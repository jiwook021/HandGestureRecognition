"""End-to-end training entrypoint for the CNN / GRU / Transformer hand-pose estimators.

Wires the authoritative pieces — :class:`ModelConfig` + :func:`build_model` (``src.models.base``),
the three registered models (``src.models.{cnn,gru,transformer}``), and the HOT3D dataset
(``src.data.hot3d_dataset``) — into an argparse-driven training loop with wing loss, an optional
bone-length consistency prior, PCK / MPJPE validation metrics, AMP (CUDA only), and best-checkpoint
saving. The saved checkpoint carries the model state dict and the serialized :class:`ModelConfig`
so ``export_onnx.py`` can reconstruct the exact graph.

The dataset yields **single-frame** samples (``crop: [C, H, W]``, ``keypoints: [K, D]``,
``visibility: [K]``). The CNN consumes those batched as ``[B, C, H, W]``. Temporal models
(GRU / Transformer) need ``[B, T, C, H, W]`` clips, so a thin :class:`_ClipDataset` wrapper stacks
``seq_len`` consecutive frames into a time axis; the model's ``[B, T, C, H, W] -> [B, T, K, D]``
contract is untouched and the same wrapper works for the synthetic and real loaders.

Runs end-to-end on ``--synthetic`` with tiny settings — no real data, no ``projectaria_tools``::

    python3 -m src.train --model cnn --synthetic --epochs 1 --batch-size 4 \
        --device cpu --output-dir /tmp/ckpt_smoke
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import random
from pathlib import Path
from typing import cast

import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from src.contracts import CROP_SIZE, SKELETON_EDGES
from src.cuda_memory import (
    cap_cuda_memory,
    find_safe_batch_size,
    is_cuda_oom,
    release_cuda,
)
from src.data.augment import AugmentedPoseDataset
from src.data.cache_dataset import CachedHot3dDataset
from src.data.hot3d_dataset import (
    DEFAULT_FRAME_STRIDE,
    SAMPLE_KEY_CROP,
    SAMPLE_KEY_KEYPOINTS,
    SAMPLE_KEY_VISIBILITY,
    Hot3dHandPoseDataset,
    SyntheticHot3dDataset,
    build_participant_split,
    find_sequence_dirs,
)
from src.models import cnn, gru, transformer  # noqa: F401  (populate MODEL_REGISTRY)
from src.models.base import ModelConfig, build_model

logger = logging.getLogger("src.train")

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers in the body)                                                 #
# --------------------------------------------------------------------------------------------- #
# Wing-loss shape. The reference recommends ``w~10, eps~2`` in *pixels*; coordinates here are
# crop-relative in ``[0, 1]``, so the pixel values are divided by ``CROP_SIZE`` to match scale.
WING_WIDTH_PX: float = 10.0
WING_EPSILON_PX: float = 2.0
WING_WIDTH_DEFAULT: float = WING_WIDTH_PX / CROP_SIZE
WING_EPSILON_DEFAULT: float = WING_EPSILON_PX / CROP_SIZE

# Optional bone-length-consistency weight (``lambda ~ 0.1`` in the reference).
BONE_LOSS_WEIGHT_DEFAULT: float = 0.1

# PCK acceptance radius as a fraction of the (normalized) crop side; a predicted keypoint counts
# as correct if its 2D error is within this distance of the ground truth.
PCK_THRESHOLD_DEFAULT: float = 0.05

# Reproducibility / loader defaults.
DEFAULT_SEED: int = 42
SYNTHETIC_TRAIN_SAMPLES: int = 64
SYNTHETIC_VAL_SAMPLES: int = 16
SYNTHETIC_SEQ_LEN: int = 8  # short clips keep the synthetic temporal smoke tiny
VAL_FRACTION: float = 0.2

# Coordinate-axis convention (x, y are always the first two coords; z, when present, follows).
# The (x, y) slice is ``[..., XY_SLICE_START:XY_SLICE_END]`` -> ``[..., :2]``.
XY_SLICE_START: int = 0
XY_SLICE_END: int = 2

# Fallback training settings used only if a yaml omits the key (every shipped config supplies them).
FALLBACK_EPOCHS: int = 1
FALLBACK_BATCH_SIZE: int = 8
FALLBACK_LR: float = 1e-3

# Optimizer / LR-schedule defaults (CLI default=None so yaml can supply them; these are the final
# fallbacks). All keep the CURRENT behavior: no weight decay, no warmup, constant LR, no augment.
WEIGHT_DECAY_DEFAULT: float = 0.0
WARMUP_EPOCHS_DEFAULT: int = 0
LR_SCHEDULE_CONSTANT: str = "constant"
LR_SCHEDULE_COSINE: str = "cosine"
LR_SCHEDULE_DEFAULT: str = LR_SCHEDULE_CONSTANT
_LR_SCHEDULE_CHOICES: tuple[str, ...] = (LR_SCHEDULE_CONSTANT, LR_SCHEDULE_COSINE)
# Linear-warmup ramps the LR from WARMUP_START_FACTOR * lr up to lr over warmup_epochs, then cosine
# annealing decays it; a tiny non-zero start avoids a dead first step at exactly 0.
WARMUP_START_FACTOR: float = 0.01
# CosineAnnealingLR needs T_max >= 1 even when warmup consumes all but the last epoch.
MIN_COSINE_T_MAX: int = 1

# Checkpoint payload keys.
CKPT_KEY_STATE_DICT: str = "state_dict"
CKPT_KEY_CONFIG: str = "config"
CKPT_KEY_MODEL_NAME: str = "model_name"
CHECKPOINT_FILENAME: str = "model.pt"

_MODEL_CHOICES: tuple[str, ...] = ("cnn", "gru", "transformer")

# Cache-directory layout produced by ``python -m src.data.cache_dataset`` (one subdir per split).
CACHE_TRAIN_SUBDIR: str = "train"
CACHE_VAL_SUBDIR: str = "val"

# System-RAM safety for temporal (GRU/Transformer) cache loaders: a 150-frame clip is large, so
# capping worker count + prefetch keeps DataLoader prefetch from exhausting the ~23 GB system RAM.
TEMPORAL_MAX_NUM_WORKERS: int = 2
TEMPORAL_PREFETCH_FACTOR: int = 2
# Floor the OOM-retry probe so a process that cannot fit even one clip fails loudly, not forever.
MIN_SAFE_BATCH_SIZE: int = 1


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
# Losses                                                                                          #
# --------------------------------------------------------------------------------------------- #
def wing_loss(
    pred: Tensor,
    target: Tensor,
    width: float = WING_WIDTH_DEFAULT,
    epsilon: float = WING_EPSILON_DEFAULT,
) -> Tensor:
    """Per-coordinate wing loss (no reduction) for normalized ``[0, 1]`` keypoint coordinates.

    Args:
        pred: predicted keypoints ``[..., K, D]`` (``...`` is ``B`` or ``B, T``).
        target: ground-truth keypoints with the same shape.
        width: linear/nonlinear switch ``w``; below it the loss is logarithmic, above it linear.
        epsilon: curvature ``eps`` controlling the log region's steepness near zero.

    Returns:
        Per-coordinate loss tensor ``[..., K, D]`` (reduce / visibility-weight caller-side).
    """
    error = (pred - target).abs()
    curvature_offset = width - width * math.log(1.0 + width / epsilon)  # C, so the branches meet
    log_region = width * torch.log(1.0 + error / epsilon)
    linear_region = error - curvature_offset
    return torch.where(error < width, log_region, linear_region)


def visibility_weighted_wing_loss(
    pred: Tensor,
    target: Tensor,
    visibility: Tensor,
    width: float = WING_WIDTH_DEFAULT,
    epsilon: float = WING_EPSILON_DEFAULT,
) -> Tensor:
    """Wing loss summed over coords, masked by per-keypoint visibility, mean over visible points.

    Args:
        pred: ``[..., K, D]`` predictions (``...`` = ``B`` for the CNN, ``B, T`` for temporal).
        target: ``[..., K, D]`` ground truth.
        visibility: ``[..., K]`` per-keypoint visibility weights in ``[0, 1]``.

    Returns:
        Scalar loss.
    """
    per_coord = wing_loss(pred, target, width=width, epsilon=epsilon)  # [..., K, D]
    per_keypoint = per_coord.sum(dim=-1)  # [..., K]
    weighted = per_keypoint * visibility
    return weighted.sum() / visibility.sum().clamp_min(1.0)


def bone_length_loss(pred: Tensor, target: Tensor) -> Tensor:
    """L1 difference between predicted and ground-truth bone lengths over :data:`SKELETON_EDGES`.

    Args:
        pred: ``[..., K, D]`` predicted keypoints.
        target: ``[..., K, D]`` ground-truth keypoints.

    Returns:
        Scalar mean absolute bone-length error (rank-agnostic over ``...``).
    """
    parent_indices = [edge[0] for edge in SKELETON_EDGES]
    child_indices = [edge[1] for edge in SKELETON_EDGES]

    def bone_lengths(keypoints: Tensor) -> Tensor:
        # keypoints: [..., K, D] -> bone lengths: [..., E]
        deltas = keypoints[..., parent_indices, :] - keypoints[..., child_indices, :]
        return torch.linalg.vector_norm(deltas, dim=-1)

    return (bone_lengths(pred) - bone_lengths(target)).abs().mean()


# --------------------------------------------------------------------------------------------- #
# Metrics (computed on validation)                                                               #
# --------------------------------------------------------------------------------------------- #
def compute_pck(
    pred: Tensor,
    target: Tensor,
    visibility: Tensor,
    threshold: float = PCK_THRESHOLD_DEFAULT,
) -> Tensor:
    """Percentage of Correct Keypoints: fraction of visible (x, y) preds within ``threshold``.

    Args:
        pred: ``[..., K, D]`` predictions; only the first two coords (x, y) are scored.
        target: ``[..., K, D]`` ground truth.
        visibility: ``[..., K]`` per-keypoint visibility mask/weight.
        threshold: acceptance radius in normalized ``[0, 1]`` crop units.

    Returns:
        Scalar PCK in ``[0, 1]``.
    """
    pred_xy = pred[..., XY_SLICE_START:XY_SLICE_END]
    target_xy = target[..., XY_SLICE_START:XY_SLICE_END]
    distances = torch.linalg.vector_norm(pred_xy - target_xy, dim=-1)  # [..., K]
    correct = (distances <= threshold).to(pred.dtype) * visibility
    return correct.sum() / visibility.sum().clamp_min(1.0)


def compute_mpjpe(pred: Tensor, target: Tensor, visibility: Tensor) -> Tensor:
    """Mean Per-Joint Position Error: visibility-weighted mean Euclidean keypoint distance.

    Args:
        pred: ``[..., K, D]`` predictions (full coord dim is scored — 2D or 3D).
        target: ``[..., K, D]`` ground truth.
        visibility: ``[..., K]`` per-keypoint visibility mask/weight.

    Returns:
        Scalar mean per-joint error in normalized units.
    """
    distances = torch.linalg.vector_norm(pred - target, dim=-1)  # [..., K]
    weighted = distances * visibility
    return weighted.sum() / visibility.sum().clamp_min(1.0)


# --------------------------------------------------------------------------------------------- #
# Clip wrapper — turns single-frame samples into [T, ...] clips for temporal models              #
# --------------------------------------------------------------------------------------------- #
class _ClipDataset(Dataset[dict[str, Tensor]]):
    """Stack ``seq_len`` consecutive frame samples into a time axis for temporal models.

    The base dataset yields ``{crop:[C,H,W], keypoints:[K,D], visibility:[K]}``; this wrapper
    returns ``{crop:[T,C,H,W], keypoints:[T,K,D], visibility:[T,K]}`` so the default collate
    produces the ``[B, T, ...]`` batch the GRU / Transformer expect. Clips are non-overlapping
    windows over the base dataset (the trailing remainder shorter than ``seq_len`` is dropped).

    Note: this assumes the base index is a single contiguous frame stream. The synthetic dataset
    satisfies that (i.i.d. frames). :class:`Hot3dHandPoseDataset` flattens *all* sequences into one
    index, so on real data a window may straddle a sequence boundary and not be a true motion clip;
    a per-sequence windowing pass should replace this wrapper for real-data temporal training.
    """

    def __init__(self, base: Dataset[dict[str, Tensor]], seq_len: int) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1; got {seq_len}")
        self._base = base
        self._seq_len = seq_len
        self._num_clips = len(cast("list[object]", base)) // seq_len

    def __len__(self) -> int:
        return self._num_clips

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        if not 0 <= index < self._num_clips:
            raise IndexError(f"clip index {index} out of range for {self._num_clips} clips")
        start = index * self._seq_len
        frames = [self._base[start + offset] for offset in range(self._seq_len)]
        return {
            SAMPLE_KEY_CROP: torch.stack([frame[SAMPLE_KEY_CROP] for frame in frames]),
            SAMPLE_KEY_KEYPOINTS: torch.stack([frame[SAMPLE_KEY_KEYPOINTS] for frame in frames]),
            SAMPLE_KEY_VISIBILITY: torch.stack([frame[SAMPLE_KEY_VISIBILITY] for frame in frames]),
        }


# --------------------------------------------------------------------------------------------- #
# Config loading                                                                                  #
# --------------------------------------------------------------------------------------------- #
class _SequenceClipDataset(Dataset[dict[str, Tensor]]):
    """Per-frame causal clips that never straddle a sequence boundary (cache path).

    Unlike :class:`_ClipDataset` (non-overlapping windows over one flat stream, which can straddle
    sequence boundaries on real data), this yields ONE clip per frame: ``clip[i]`` is the ``T``
    frames ending at ``i`` within the SAME sequence id, left-padded by repeating the sequence's
    first frame when fewer than ``T`` earlier frames exist. This matches the causal,
    streaming-inference clip the temporal models are trained for. The clip count stays ``N`` (the
    frame count), not ``N // T``, and the time axis is ordered oldest -> newest.

    Returns ``{crop:[T,C,H,W], keypoints:[T,K,D], visibility:[T,K]}`` per item so the default
    collate yields the ``[B, T, ...]`` batch the GRU / Transformer expect.
    """

    def __init__(
        self,
        base: CachedHot3dDataset,
        seq_len: int,
        sequence_ids: np.ndarray,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1; got {seq_len}")
        self._base = base
        self._seq_len = seq_len
        self._num_frames = len(base)
        if len(sequence_ids) != self._num_frames:
            raise ValueError(
                f"sequence_ids length {len(sequence_ids)} != base length {self._num_frames}"
            )
        # For each frame, the start index of its sequence run, so a clip never reaches earlier.
        self._sequence_start = self._compute_sequence_starts(sequence_ids)

    @staticmethod
    def _compute_sequence_starts(sequence_ids: np.ndarray) -> list[int]:
        """Per frame index, the first index of the contiguous run sharing its sequence id."""
        sequence_start: list[int] = []
        run_start = 0
        for index in range(len(sequence_ids)):
            if index > 0 and sequence_ids[index] != sequence_ids[index - 1]:
                run_start = index
            sequence_start.append(run_start)
        return sequence_start

    def __len__(self) -> int:
        return self._num_frames

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        if not 0 <= index < self._num_frames:
            raise IndexError(f"clip index {index} out of range for {self._num_frames} frames")
        run_start = self._sequence_start[index]
        # Oldest -> newest indices of the causal window, clamped to the sequence start so it never
        # crosses into the previous sequence; the shortfall is filled by repeating the first
        # available frame in this window (run_start).
        frame_indices = [
            max(run_start, index - self._seq_len + 1 + offset)
            for offset in range(self._seq_len)
        ]
        frames = [self._base[frame_index] for frame_index in frame_indices]
        return {
            SAMPLE_KEY_CROP: torch.stack([frame[SAMPLE_KEY_CROP] for frame in frames]),
            SAMPLE_KEY_KEYPOINTS: torch.stack([frame[SAMPLE_KEY_KEYPOINTS] for frame in frames]),
            SAMPLE_KEY_VISIBILITY: torch.stack(
                [frame[SAMPLE_KEY_VISIBILITY] for frame in frames]
            ),
        }


def _load_yaml(config_path: Path) -> dict[str, object]:
    """Load a ``configs/*.yaml`` file into a plain dict (or empty dict if the file is empty)."""
    if not config_path.is_file():
        raise FileNotFoundError(f"config file missing: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"config {config_path} must be a mapping; got {type(loaded).__name__}")
    return loaded


def build_model_config(yaml_values: dict[str, object]) -> ModelConfig:
    """Construct a :class:`ModelConfig` from yaml, keeping only fields the dataclass declares.

    The yaml files mix model dims with training-only keys (``batch_size``, ``lr``, ``device`` ...)
    and a few aliases (``causal_mask`` rather than ``causal``); only the recognized
    :class:`ModelConfig` fields are forwarded so construction never raises ``TypeError``.
    """
    valid_fields = {field.name for field in dataclasses.fields(ModelConfig)}
    config_kwargs = {key: value for key, value in yaml_values.items() if key in valid_fields}
    return ModelConfig(**config_kwargs)


# --------------------------------------------------------------------------------------------- #
# Dataset construction (synthetic and real share the single-frame -> clip contract)              #
# --------------------------------------------------------------------------------------------- #
def _maybe_augment(
    train_frames: Dataset[dict[str, Tensor]], augment: bool, seed: int
) -> Dataset[dict[str, Tensor]]:
    """Wrap the TRAIN frame dataset in :class:`AugmentedPoseDataset` when ``augment`` is set.

    Augmentation is applied to single-frame samples (``{crop:[C,H,W], ...}``) BEFORE any temporal
    clip wrapper, so a temporal model still gets per-frame augmented clips. Val is never augmented.
    """
    if not augment:
        return train_frames
    return AugmentedPoseDataset(train_frames, seed=seed)


def _build_datasets(
    args: argparse.Namespace,
    config: ModelConfig,
    is_temporal: bool,
    seq_len: int,
) -> tuple[Dataset[dict[str, Tensor]], Dataset[dict[str, Tensor]]]:
    """Build (train, val) datasets, wrapping in clips when the model is temporal.

    Three source paths: ``--synthetic`` (hermetic), ``--cache-dir`` (fork-safe decode-once cache),
    and the default VRS loader. On the cache path the temporal wrapper assembles per-frame causal
    clips WITHIN each sequence id (no boundary straddle); the other paths keep the flat-stream
    :class:`_ClipDataset`. When ``--augment`` is set the TRAIN frames (only) are wrapped in
    :class:`AugmentedPoseDataset` before any clip wrapper; the val set stays clean.
    """
    augment = bool(args.augment)
    if args.cache_dir is not None:
        cache_root = Path(args.cache_dir)
        train_cache = CachedHot3dDataset(cache_root / CACHE_TRAIN_SUBDIR, config=config)
        val_cache = CachedHot3dDataset(cache_root / CACHE_VAL_SUBDIR, config=config)
        train_frames: Dataset[dict[str, Tensor]] = _maybe_augment(
            train_cache, augment, args.seed
        )
        if is_temporal:
            return (
                _SequenceClipDataset(train_frames, seq_len, train_cache.sequence_ids),
                _SequenceClipDataset(val_cache, seq_len, val_cache.sequence_ids),
            )
        return train_frames, val_cache

    if args.synthetic:
        train_source: Dataset[dict[str, Tensor]] = SyntheticHot3dDataset(
            num_samples=SYNTHETIC_TRAIN_SAMPLES, config=config, seed=args.seed
        )
        val_frames: Dataset[dict[str, Tensor]] = SyntheticHot3dDataset(
            num_samples=SYNTHETIC_VAL_SAMPLES, config=config, seed=args.seed + 1
        )
    else:
        data_root = Path(args.data_root)
        sequence_dirs = find_sequence_dirs(data_root)
        if args.max_sequences is not None:
            sequence_dirs = sequence_dirs[: args.max_sequences]
        if not sequence_dirs:
            raise FileNotFoundError(f"no HOT3D sequence directories found under {data_root}")
        split = build_participant_split(sequence_dirs, val_fraction=VAL_FRACTION, seed=args.seed)
        train_source = Hot3dHandPoseDataset(
            split.train_sequences, config=config, frame_stride=args.frame_stride
        )
        val_frames = Hot3dHandPoseDataset(
            split.val_sequences, config=config, frame_stride=args.frame_stride
        )

    train_frames = _maybe_augment(train_source, augment, args.seed)
    if is_temporal:
        return _ClipDataset(train_frames, seq_len), _ClipDataset(val_frames, seq_len)
    return train_frames, val_frames


def _resolve_seq_len(args: argparse.Namespace, config: ModelConfig) -> int:
    """Pick the clip length: short for the synthetic smoke, the config ``seq_len`` otherwise."""
    return SYNTHETIC_SEQ_LEN if args.synthetic else config.seq_len


# --------------------------------------------------------------------------------------------- #
# Train / validate one epoch                                                                      #
# --------------------------------------------------------------------------------------------- #
def _compute_loss(
    pred: Tensor,
    keypoints: Tensor,
    visibility: Tensor,
    bone_weight: float,
) -> Tensor:
    """Total loss = visibility-weighted wing loss + ``bone_weight`` * bone-length consistency."""
    loss = visibility_weighted_wing_loss(pred, keypoints, visibility)
    if bone_weight > 0.0:
        loss = loss + bone_weight * bone_length_loss(pred, keypoints)
    return loss


def _run_train_epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, Tensor]],
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
    bone_weight: float,
) -> float:
    """One training pass; returns the mean per-batch loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    for batch in loader:
        crop = batch[SAMPLE_KEY_CROP].to(device, non_blocking=True)
        keypoints = batch[SAMPLE_KEY_KEYPOINTS].to(device, non_blocking=True)
        visibility = batch[SAMPLE_KEY_VISIBILITY].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp):
            pred = model(crop)
            loss = _compute_loss(pred, keypoints, visibility, bone_weight)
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
    bone_weight: float,
    pck_threshold: float,
) -> tuple[float, float, float]:
    """One validation pass; returns ``(mean_loss, pck, mpjpe)``."""
    model.eval()
    total_loss = 0.0
    total_pck = 0.0
    total_mpjpe = 0.0
    num_batches = 0
    with torch.inference_mode():
        for batch in loader:
            crop = batch[SAMPLE_KEY_CROP].to(device, non_blocking=True)
            keypoints = batch[SAMPLE_KEY_KEYPOINTS].to(device, non_blocking=True)
            visibility = batch[SAMPLE_KEY_VISIBILITY].to(device, non_blocking=True)

            pred = model(crop)
            total_loss += _compute_loss(pred, keypoints, visibility, bone_weight).item()
            total_pck += compute_pck(pred, keypoints, visibility, pck_threshold).item()
            total_mpjpe += compute_mpjpe(pred, keypoints, visibility).item()
            num_batches += 1

    divisor = max(num_batches, 1)
    return total_loss / divisor, total_pck / divisor, total_mpjpe / divisor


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
def _parse_args() -> argparse.Namespace:
    """Parse the training CLI. CLI flags override yaml; yaml overrides ModelConfig defaults."""
    parser = argparse.ArgumentParser(description="Train a HOT3D hand-pose estimator.")
    parser.add_argument("--model", required=True, choices=_MODEL_CHOICES, help="model to train")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="path to configs/<model>.yaml (defaults to configs/<model>.yaml)",
    )
    parser.add_argument("--data-root", type=str, default="data/hot3d", help="HOT3D dataset root")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help=(
            "load a decode-once cache from <cache-dir>/{train,val} (fork-safe; allows "
            "num_workers>0) instead of the VRS loader; build with python -m src.data.cache_dataset"
        ),
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=DEFAULT_FRAME_STRIDE,
        help="VRS loader: keep every Nth annotated frame per sequence (ignored on --cache-dir)",
    )
    parser.add_argument(
        "--max-sequences",
        type=str,
        default=None,
        help="cap on sequence directories (int or 'None')",
    )
    parser.add_argument("--epochs", type=int, default=None, help="override yaml epoch count")
    parser.add_argument("--batch-size", type=int, default=None, help="override yaml batch size")
    parser.add_argument("--lr", type=float, default=None, help="override yaml learning rate")
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="AdamW weight decay (override yaml; default 0.0 keeps current behavior)",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=None,
        help="linear LR warmup epochs before cosine annealing (cosine schedule only; default 0)",
    )
    parser.add_argument(
        "--lr-schedule",
        type=str,
        default=None,
        choices=_LR_SCHEDULE_CHOICES,
        help="LR schedule: 'constant' (default) or 'cosine' (warmup then cosine annealing)",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="wrap the TRAIN dataset in AugmentedPoseDataset (geometric + photometric); val stays "
        "clean",
    )
    parser.add_argument("--device", type=str, default=None, help="torch device (cpu/cuda)")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="train on SyntheticHot3dDataset (smoke/CI; no real data needed)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="checkpoints", help="root checkpoint directory"
    )
    parser.add_argument(
        "--bone-loss-weight",
        type=float,
        default=BONE_LOSS_WEIGHT_DEFAULT,
        help="lambda for the optional bone-length consistency loss (0 disables it)",
    )
    parser.add_argument(
        "--pck-threshold",
        type=float,
        default=PCK_THRESHOLD_DEFAULT,
        help="PCK acceptance radius in normalized crop units",
    )
    return parser.parse_args()


def _resolve_int_or_none(raw: str | None) -> int | None:
    """Parse a ``--max-sequences``-style argument that may be an int or the literal 'None'."""
    if raw is None or raw.strip().lower() in {"none", ""}:
        return None
    return int(raw)


def _resolve_settings(
    args: argparse.Namespace, yaml_values: dict[str, object]
) -> tuple[int, int, float, torch.device]:
    """Resolve epochs / batch_size / lr / device with CLI > yaml > built-in-default precedence."""
    epochs = (
        args.epochs
        if args.epochs is not None
        else int(cast("int", yaml_values.get("epochs", FALLBACK_EPOCHS)))
    )
    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else int(cast("int", yaml_values.get("batch_size", FALLBACK_BATCH_SIZE)))
    )
    lr = (
        args.lr if args.lr is not None else float(cast("float", yaml_values.get("lr", FALLBACK_LR)))
    )
    device_str = args.device if args.device is not None else str(yaml_values.get("device", "cpu"))
    return epochs, batch_size, lr, torch.device(device_str)


@dataclasses.dataclass(frozen=True)
class _OptimSettings:
    """Resolved optimizer / LR-schedule / augmentation knobs (CLI > yaml > built-in default)."""

    weight_decay: float
    warmup_epochs: int
    lr_schedule: str
    augment: bool


def _resolve_optim_settings(
    args: argparse.Namespace, yaml_values: dict[str, object]
) -> _OptimSettings:
    """Resolve weight_decay / warmup_epochs / lr_schedule / augment with CLI > yaml > default."""
    weight_decay = (
        args.weight_decay
        if args.weight_decay is not None
        else float(cast("float", yaml_values.get("weight_decay", WEIGHT_DECAY_DEFAULT)))
    )
    warmup_epochs = (
        args.warmup_epochs
        if args.warmup_epochs is not None
        else int(cast("int", yaml_values.get("warmup_epochs", WARMUP_EPOCHS_DEFAULT)))
    )
    lr_schedule = (
        args.lr_schedule
        if args.lr_schedule is not None
        else str(yaml_values.get("lr_schedule", LR_SCHEDULE_DEFAULT))
    )
    # store_true can never be None, so OR it with the yaml key (CLI flag wins when present).
    augment = bool(args.augment) or bool(yaml_values.get("augment", False))
    return _OptimSettings(
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        lr_schedule=lr_schedule,
        augment=augment,
    )


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_schedule: str,
    warmup_epochs: int,
    epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build a per-epoch LR scheduler, or ``None`` for the constant schedule (current behavior).

    For ``cosine``: linear warmup over ``warmup_epochs`` (LR ramps from a tiny start factor up to
    the base LR), then cosine annealing over the remaining epochs. ``T_max`` is floored at
    :data:`MIN_COSINE_T_MAX` so a warmup that consumes all but the last epoch is still valid.
    """
    if lr_schedule != LR_SCHEDULE_COSINE:
        return None
    cosine_epochs = max(epochs - warmup_epochs, MIN_COSINE_T_MAX)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cosine_epochs)
    if warmup_epochs <= 0:
        return cosine
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=WARMUP_START_FACTOR, total_iters=warmup_epochs
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )


# --------------------------------------------------------------------------------------------- #
# DataLoader worker / RAM policy                                                                  #
# --------------------------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True)
class _LoaderPolicy:
    """Resolved DataLoader settings for the active source path (cache / VRS / synthetic).

    ``num_workers`` and ``pin_memory`` follow the path: the cache path may fork workers (it is
    fork-safe), but for temporal models we cap workers and disable pin/persistence so prefetched
    150-frame clips do not exhaust system RAM; the VRS/synthetic path stays single-process.
    ``persistent_workers`` keeps cache workers alive across epochs for the CNN path (fewer forks),
    but is disabled for temporal so worker-resident 150-frame clips are not held across epochs.
    """

    num_workers: int
    pin_memory: bool
    persistent_workers: bool


def _resolve_loader_policy(
    args: argparse.Namespace,
    yaml_values: dict[str, object],
    device: torch.device,
    is_temporal: bool,
) -> _LoaderPolicy:
    """Pick (num_workers, pin_memory) by source path and model kind (see :class:`_LoaderPolicy`)."""
    # VRS / synthetic: forced single-process (the VRS C++ reader handle is not fork-safe; spawning
    # workers for the tiny synthetic smoke is pure overhead).
    if args.cache_dir is None:
        return _LoaderPolicy(
            num_workers=0, pin_memory=device.type == "cuda", persistent_workers=False
        )

    config_num_workers = int(cast("int", yaml_values.get("num_workers", 0)))
    if is_temporal:
        # System-RAM safety: cap workers, drop pin_memory, and do NOT persist workers so prefetched
        # 150-frame clips are not held resident across epochs.
        return _LoaderPolicy(
            num_workers=min(config_num_workers, TEMPORAL_MAX_NUM_WORKERS),
            pin_memory=False,
            persistent_workers=False,
        )
    # CNN (single-frame) cache path keeps the existing fast settings (persistent workers, pin).
    return _LoaderPolicy(
        num_workers=config_num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config_num_workers > 0,
    )


def _build_loader(
    dataset: Dataset[dict[str, Tensor]],
    batch_size: int,
    policy: _LoaderPolicy,
    *,
    shuffle: bool,
) -> DataLoader[dict[str, Tensor]]:
    """Build a DataLoader, including ``prefetch_factor``/``persistent_workers`` only when valid.

    Both kwargs raise ``ValueError`` when ``num_workers == 0``, so they are passed only for the
    multi-worker (cache) path; ``persistent_workers`` keeps cache workers alive across epochs.
    """
    loader_kwargs: dict[str, object] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": policy.num_workers,
        "pin_memory": policy.pin_memory,
        "drop_last": False,
    }
    if policy.num_workers > 0:
        loader_kwargs["prefetch_factor"] = TEMPORAL_PREFETCH_FACTOR
        loader_kwargs["persistent_workers"] = policy.persistent_workers
    return DataLoader(dataset, **loader_kwargs)  # type: ignore[arg-type]


def _build_train_val_loaders(
    train_dataset: Dataset[dict[str, Tensor]],
    val_dataset: Dataset[dict[str, Tensor]],
    batch_size: int,
    policy: _LoaderPolicy,
) -> tuple[DataLoader[dict[str, Tensor]], DataLoader[dict[str, Tensor]]]:
    """Build the (train, val) DataLoaders at ``batch_size`` under the resolved worker policy."""
    train_loader = _build_loader(train_dataset, batch_size, policy, shuffle=True)
    val_loader = _build_loader(val_dataset, batch_size, policy, shuffle=False)
    return train_loader, val_loader


def _run_one_train_step(
    model: nn.Module,
    batch: dict[str, Tensor],
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
    bone_weight: float,
) -> None:
    """Run exactly one real forward+backward+optimizer step (used by the batch-size probe)."""
    crop = batch[SAMPLE_KEY_CROP].to(device, non_blocking=True)
    keypoints = batch[SAMPLE_KEY_KEYPOINTS].to(device, non_blocking=True)
    visibility = batch[SAMPLE_KEY_VISIBILITY].to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with autocast(device_type=device.type, enabled=use_amp):
        pred = model(crop)
        loss = _compute_loss(pred, keypoints, visibility, bone_weight)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()


# --------------------------------------------------------------------------------------------- #
# Entrypoint                                                                                      #
# --------------------------------------------------------------------------------------------- #
def main() -> None:
    """Wire config, data, model, optimizer and the train/val loop; checkpoint the best epoch."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args()
    args.max_sequences = _resolve_int_or_none(args.max_sequences)

    config_path = (
        Path(args.config)
        if args.config is not None
        else Path("configs") / f"{args.model}.yaml"
    )
    yaml_values = _load_yaml(config_path)
    config = build_model_config(yaml_values)

    seed = int(cast("int", yaml_values.get("seed", DEFAULT_SEED)))
    args.seed = seed
    set_seed(seed)

    epochs, batch_size, lr, device = _resolve_settings(args, yaml_values)
    optim_settings = _resolve_optim_settings(args, yaml_values)
    args.augment = optim_settings.augment  # _build_datasets reads the resolved (CLI-or-yaml) value
    use_amp = bool(yaml_values.get("amp", False)) and device.type == "cuda"

    # CUDA-API VRAM guarantee: hard-cap the process to a fraction of the currently-free VRAM, then
    # clear any leftover cache so the cap reflects a clean baseline. No-ops on CPU.
    cap_cuda_memory(device)
    release_cuda(device)

    model = build_model(args.model, config).to(device)
    is_temporal = bool(getattr(model, "temporal", False))
    seq_len = _resolve_seq_len(args, config)

    train_dataset, val_dataset = _build_datasets(args, config, is_temporal, seq_len)
    loader_policy = _resolve_loader_policy(args, yaml_values, device, is_temporal)

    optimizer: torch.optim.Optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=optim_settings.weight_decay
    )
    scaler = GradScaler(device=device.type, enabled=use_amp)

    # Probe the largest safe batch size with the CUDA API: run ONE real train step at the trial
    # batch size and halve on OOM until it fits. This is the empirical guarantee the run will not
    # exceed VRAM. On CPU/synthetic the single tiny step simply succeeds and returns the start size.
    def _try_train_step(trial_batch_size: int) -> None:
        probe_loader = _build_loader(
            train_dataset,
            trial_batch_size,
            _LoaderPolicy(num_workers=0, pin_memory=False, persistent_workers=False),
            shuffle=True,
        )
        probe_batch = next(iter(probe_loader))
        _run_one_train_step(
            model, probe_batch, optimizer, scaler, device, use_amp, args.bone_loss_weight
        )

    batch_size = find_safe_batch_size(
        _try_train_step, start_batch_size=batch_size, min_batch_size=MIN_SAFE_BATCH_SIZE
    )
    # Discard the probe step's gradients/cache so epoch 1 starts clean.
    optimizer.zero_grad(set_to_none=True)
    release_cuda(device)

    train_loader, val_loader = _build_train_val_loaders(
        train_dataset, val_dataset, batch_size, loader_policy
    )

    checkpoint_path = Path(args.output_dir) / args.model / CHECKPOINT_FILENAME
    logger.info(
        "training model=%s temporal=%s device=%s epochs=%d batch_size=%d lr=%g amp=%s seq_len=%s "
        "num_workers=%d pin_memory=%s",
        args.model, is_temporal, device, epochs, batch_size, lr, use_amp,
        seq_len if is_temporal else "n/a", loader_policy.num_workers, loader_policy.pin_memory,
    )
    logger.info("train samples=%d val samples=%d", len(train_dataset), len(val_dataset))

    scheduler = _build_lr_scheduler(
        optimizer, optim_settings.lr_schedule, optim_settings.warmup_epochs, epochs
    )
    logger.info(
        "lr_schedule=%s weight_decay=%g warmup_epochs=%d augment=%s",
        optim_settings.lr_schedule, optim_settings.weight_decay,
        optim_settings.warmup_epochs, optim_settings.augment,
    )

    best_val_loss = math.inf
    epoch = 0
    while epoch < epochs:
        try:
            train_loss = _run_train_epoch(
                model, train_loader, optimizer, scaler, device, use_amp, args.bone_loss_weight
            )
        except Exception as exc:  # non-OOM re-raised below; OOM is recovered
            if not is_cuda_oom(exc):
                raise
            release_cuda(device)
            if batch_size <= MIN_SAFE_BATCH_SIZE:
                logger.error("OOM at batch_size=%d (floor) during epoch %d; cannot recover",
                             batch_size, epoch + 1)
                raise
            batch_size = max(batch_size // 2, MIN_SAFE_BATCH_SIZE)
            logger.warning(
                "CUDA OOM mid-run; halving batch_size to %d, rebuilding loaders, retrying epoch %d",
                batch_size, epoch + 1,
            )
            train_loader, val_loader = _build_train_val_loaders(
                train_dataset, val_dataset, batch_size, loader_policy
            )
            continue  # retry the SAME epoch at the reduced batch size

        val_loss, val_pck, val_mpjpe = _run_validation(
            model, val_loader, device, args.bone_loss_weight, args.pck_threshold
        )
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            "epoch %d/%d | lr=%.6g | train_loss=%.5f | val_loss=%.5f | PCK@%.2f=%.4f | MPJPE=%.5f",
            epoch + 1, epochs, current_lr, train_loss, val_loss,
            args.pck_threshold, val_pck, val_mpjpe,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _save_checkpoint(model, config, args.model, checkpoint_path)
            logger.info("saved best checkpoint -> %s (val_loss=%.5f)", checkpoint_path, val_loss)
        # Step the LR scheduler ONCE per SUCCESSFUL epoch only — never in the OOM-retry `continue`
        # branch above, which re-runs the same epoch and must not advance the schedule.
        if scheduler is not None:
            scheduler.step()
        epoch += 1

    # Guarantee a checkpoint exists even if validation never improved (e.g. empty val set).
    if not checkpoint_path.is_file():
        _save_checkpoint(model, config, args.model, checkpoint_path)
        logger.info("saved final checkpoint -> %s", checkpoint_path)

    # Release VRAM so a chained cnn->gru->transformer driver does not accumulate device memory.
    release_cuda(device)


if __name__ == "__main__":
    main()
