"""Tests for ``src.train`` — wing loss, PCK/MPJPE metrics, and a synthetic training step.

Hermetic: CPU only, a 2-sample synthetic loader, no real data.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from src.contracts import NUM_KEYPOINTS
from src.data.hot3d_dataset import (
    SAMPLE_KEY_CROP,
    SAMPLE_KEY_KEYPOINTS,
    SAMPLE_KEY_VISIBILITY,
    SyntheticHot3dDataset,
)
from src.models.base import ModelConfig, build_model
from src.train import (
    CKPT_KEY_CONFIG,
    CKPT_KEY_STATE_DICT,
    _save_checkpoint,
    compute_mpjpe,
    compute_pck,
    set_seed,
    visibility_weighted_wing_loss,
    wing_loss,
)

_K: int = NUM_KEYPOINTS
_D: int = 2


def _make_config() -> ModelConfig:
    return ModelConfig(coord_dim=_D, feat_dim=16)


# --------------------------------------------------------------------------------------------- #
# wing_loss                                                                                       #
# --------------------------------------------------------------------------------------------- #
def test_wing_loss_zero_at_perfect_prediction() -> None:
    """Wing loss is exactly zero where prediction equals target."""
    target = torch.rand(2, _K, _D)
    loss = wing_loss(target, target)
    assert torch.allclose(loss, torch.zeros_like(loss), atol=1e-7)


def test_wing_loss_is_finite_and_nonnegative() -> None:
    """Wing loss is finite and non-negative for arbitrary inputs."""
    pred = torch.randn(2, _K, _D)
    target = torch.randn(2, _K, _D)
    loss = wing_loss(pred, target)
    assert torch.isfinite(loss).all()
    assert float(loss.min()) >= 0.0


def test_wing_loss_decreases_with_closer_predictions() -> None:
    """A prediction nearer the target yields a smaller total wing loss than a farther one."""
    target = torch.zeros(1, _K, _D)
    near = torch.full((1, _K, _D), 0.01)
    far = torch.full((1, _K, _D), 0.5)
    assert float(wing_loss(near, target).sum()) < float(wing_loss(far, target).sum())


@pytest.mark.parametrize(
    "shape",
    [(3, _K, _D), (2, 4, _K, _D)],  # [B, K, D] and [B, T, K, D]
)
def test_wing_loss_handles_batched_and_temporal_shapes(shape: tuple[int, ...]) -> None:
    """Wing loss is rank-agnostic: it preserves ``[B,K,D]`` and ``[B,T,K,D]`` shapes."""
    pred = torch.randn(*shape)
    target = torch.randn(*shape)
    loss = wing_loss(pred, target)
    assert tuple(loss.shape) == shape
    assert torch.isfinite(loss).all()


def test_visibility_weighted_wing_loss_is_scalar_and_finite() -> None:
    """The reduced visibility-weighted wing loss is a finite scalar."""
    pred = torch.randn(2, _K, _D)
    target = torch.randn(2, _K, _D)
    visibility = torch.ones(2, _K)
    loss = visibility_weighted_wing_loss(pred, target, visibility)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


# --------------------------------------------------------------------------------------------- #
# metrics                                                                                         #
# --------------------------------------------------------------------------------------------- #
def test_pck_in_unit_interval_and_one_at_perfect() -> None:
    """PCK lies in ``[0, 1]`` and equals 1 when predictions match the target exactly."""
    target = torch.rand(2, _K, _D)
    visibility = torch.ones(2, _K)

    perfect = compute_pck(target, target, visibility)
    assert torch.allclose(perfect, torch.ones_like(perfect))

    pred = torch.rand(2, _K, _D)
    value = compute_pck(pred, target, visibility)
    assert 0.0 <= float(value) <= 1.0


def test_mpjpe_zero_at_perfect_prediction() -> None:
    """MPJPE is zero when predictions match the target exactly, and non-negative otherwise."""
    target = torch.rand(2, _K, _D)
    visibility = torch.ones(2, _K)
    assert torch.allclose(compute_mpjpe(target, target, visibility), torch.zeros(()))

    pred = target + 0.3
    assert float(compute_mpjpe(pred, target, visibility)) > 0.0


# --------------------------------------------------------------------------------------------- #
# one synthetic training step                                                                     #
# --------------------------------------------------------------------------------------------- #
def test_overfit_single_batch_reduces_loss() -> None:
    """Repeated optimizer steps on one fixed synthetic batch drive the loss down."""
    set_seed(0)
    device = torch.device("cpu")
    config = _make_config()
    model = build_model("cnn", config).to(device)
    model.train()

    dataset = SyntheticHot3dDataset(num_samples=4, config=config, seed=0)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    crop = batch[SAMPLE_KEY_CROP].to(device)
    keypoints = batch[SAMPLE_KEY_KEYPOINTS].to(device)
    visibility = batch[SAMPLE_KEY_VISIBILITY].to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses: list[float] = []
    for _ in range(25):
        optimizer.zero_grad(set_to_none=True)
        loss = visibility_weighted_wing_loss(model(crop), keypoints, visibility)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))

    assert losses[-1] < losses[0]


def test_checkpoint_roundtrip_restores_weights(tmp_path: Path) -> None:
    """A saved checkpoint reloads into a fresh model and restores identical weights.

    Reloads manually (torch.load -> ModelConfig(**config) -> build_model -> load_state_dict)
    because ``src.export_onnx.load_checkpoint`` cannot read a train.py checkpoint (see reported
    source bugs).
    """
    set_seed(1)
    config = _make_config()
    model = build_model("cnn", config)
    checkpoint_path = tmp_path / "cnn" / "model.pt"

    _save_checkpoint(model, config, "cnn", checkpoint_path)
    assert checkpoint_path.is_file()

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert CKPT_KEY_STATE_DICT in payload
    assert CKPT_KEY_CONFIG in payload

    reloaded_config = ModelConfig(**payload[CKPT_KEY_CONFIG])
    assert reloaded_config == dataclasses.replace(config)

    reloaded = build_model("cnn", reloaded_config)
    reloaded.load_state_dict(payload[CKPT_KEY_STATE_DICT])

    for original, restored in zip(model.parameters(), reloaded.parameters(), strict=True):
        assert torch.equal(original, restored)
