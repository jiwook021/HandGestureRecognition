"""Tests for the augmentation / cosine-LR / weight-decay training knobs added to ``src.train``.

Hermetic: CPU only, the synthetic dataset, no real data and no ``projectaria_tools``. Covers the
end-to-end ``--augment --lr-schedule cosine --warmup-epochs 1`` smoke (checkpoint written) and the
``_build_lr_scheduler`` warmup-then-cosine LR curve in isolation.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest
import torch

from src.data.augment import AugmentedPoseDataset
from src.data.cache_dataset import CachedHot3dDataset, build_cache
from src.data.hot3d_dataset import SyntheticHot3dDataset
from src.models.base import ModelConfig
from src.train import (
    LR_SCHEDULE_CONSTANT,
    LR_SCHEDULE_COSINE,
    _build_datasets,
    _build_lr_scheduler,
    main,
)


def _make_args(**overrides: object) -> object:
    """A minimal argparse-like namespace for ``_build_datasets`` (only the attrs it reads)."""
    import argparse

    base = dict(
        cache_dir=None,
        synthetic=True,
        augment=False,
        seed=0,
        data_root="data/hot3d",
        max_sequences=None,
        frame_stride=1,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


# --------------------------------------------------------------------------------------------- #
# LR scheduler: warmup then cosine                                                                #
# --------------------------------------------------------------------------------------------- #
def test_cosine_warmup_lr_increases_then_decreases() -> None:
    """With warmup, the per-epoch LR ramps up during warmup then cosine-anneals back down."""
    base_lr = 0.1
    warmup_epochs = 3
    epochs = 12
    optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=base_lr)
    scheduler = _build_lr_scheduler(
        optimizer, LR_SCHEDULE_COSINE, warmup_epochs=warmup_epochs, epochs=epochs
    )
    assert scheduler is not None

    learning_rates: list[float] = []
    for _ in range(epochs):
        learning_rates.append(optimizer.param_groups[0]["lr"])
        scheduler.step()

    # Warmup region strictly increases: the linear ramp climbs from the tiny start factor up to the
    # base LR, which is first reached at index ``warmup_epochs`` (LinearLR hits base_lr at its last
    # iter, before cosine annealing begins).
    rising = learning_rates[: warmup_epochs + 1]
    assert all(earlier < later for earlier, later in itertools.pairwise(rising))
    peak_index = max(range(len(learning_rates)), key=lambda i: learning_rates[i])
    assert peak_index == warmup_epochs
    assert learning_rates[peak_index] == pytest.approx(base_lr, rel=1e-6)
    # After the peak the cosine region decreases overall (increasing-then-decreasing curve).
    falling = learning_rates[warmup_epochs:]
    assert all(earlier >= later for earlier, later in itertools.pairwise(falling))
    assert learning_rates[-1] < learning_rates[peak_index]


def test_constant_schedule_returns_none() -> None:
    """The constant schedule (current behavior) builds no scheduler."""
    optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
    assert (
        _build_lr_scheduler(optimizer, LR_SCHEDULE_CONSTANT, warmup_epochs=0, epochs=10) is None
    )


def test_cosine_without_warmup_anneals_monotonically() -> None:
    """warmup_epochs=0 yields a plain cosine schedule (no ill-defined SequentialLR milestone)."""
    base_lr = 0.1
    epochs = 8
    optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=base_lr)
    scheduler = _build_lr_scheduler(
        optimizer, LR_SCHEDULE_COSINE, warmup_epochs=0, epochs=epochs
    )
    assert scheduler is not None

    learning_rates: list[float] = []
    for _ in range(epochs):
        learning_rates.append(optimizer.param_groups[0]["lr"])
        scheduler.step()
    assert learning_rates[0] == pytest.approx(base_lr, rel=1e-6)
    assert learning_rates[-1] < learning_rates[0]


# --------------------------------------------------------------------------------------------- #
# --augment wraps the TRAIN dataset only                                                          #
# --------------------------------------------------------------------------------------------- #
def test_augment_wraps_train_not_val() -> None:
    """``--augment`` wraps the synthetic TRAIN dataset in AugmentedPoseDataset; val stays clean."""
    config = ModelConfig(coord_dim=2, feat_dim=16)
    train_dataset, val_dataset = _build_datasets(
        _make_args(augment=True), config, is_temporal=False, seq_len=1
    )
    assert isinstance(train_dataset, AugmentedPoseDataset)
    assert isinstance(val_dataset, SyntheticHot3dDataset)


def test_no_augment_leaves_train_unwrapped() -> None:
    """Without ``--augment`` the train dataset is the bare synthetic dataset (current behavior)."""
    config = ModelConfig(coord_dim=2, feat_dim=16)
    train_dataset, _ = _build_datasets(
        _make_args(augment=False), config, is_temporal=False, seq_len=1
    )
    assert isinstance(train_dataset, SyntheticHot3dDataset)


def test_cache_dir_augment_wraps_train_not_val(tmp_path: Path) -> None:
    """The ``--cache-dir`` fast path also augments TRAIN only when ``--augment`` is set.

    Builds tiny synthetic train/val caches (no real data) and confirms ``_build_datasets`` wraps the
    cached TRAIN set in AugmentedPoseDataset while the val cache stays a clean CachedHot3dDataset.
    """
    config = ModelConfig(coord_dim=2, feat_dim=16)
    cache_root = tmp_path / "cache"
    build_cache(SyntheticHot3dDataset(num_samples=4, config=config, seed=0), cache_root / "train")
    build_cache(SyntheticHot3dDataset(num_samples=4, config=config, seed=1), cache_root / "val")

    train_dataset, val_dataset = _build_datasets(
        _make_args(synthetic=False, augment=True, cache_dir=str(cache_root)),
        config,
        is_temporal=False,
        seq_len=1,
    )
    assert isinstance(train_dataset, AugmentedPoseDataset)
    assert isinstance(val_dataset, CachedHot3dDataset)


# --------------------------------------------------------------------------------------------- #
# End-to-end synthetic train with the new flags (writes a checkpoint)                             #
# --------------------------------------------------------------------------------------------- #
def test_synthetic_train_with_augment_and_cosine_writes_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 2-epoch synthetic CNN train with augment + cosine warmup completes and checkpoints."""
    output_dir = tmp_path / "ckpt"
    argv = [
        "src.train",
        "--model", "cnn",
        "--synthetic",
        "--epochs", "2",
        "--device", "cpu",
        "--augment",
        "--lr-schedule", "cosine",
        "--warmup-epochs", "1",
        "--weight-decay", "0.0001",
        "--output-dir", str(output_dir),
    ]
    monkeypatch.setattr("sys.argv", argv)
    main()

    checkpoint_path = output_dir / "cnn" / "model.pt"
    assert checkpoint_path.is_file()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert "state_dict" in payload
