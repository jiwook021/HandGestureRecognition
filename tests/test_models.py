"""Tests for the model registry / factory and the CNN / GRU / Transformer forward + backward.

All hermetic: tiny synthetic tensors, CPU only, no dataset.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from src.contracts import CROP_SIZE, NUM_KEYPOINTS
from src.models.base import MODEL_REGISTRY, BaseEstimator, ModelConfig, build_model

_BATCH: int = 2
_SEQ_LEN: int = 4


def _make_config(coord_dim: int) -> ModelConfig:
    """A tiny config (small widths/depth) at the requested coord dim; nhead divides d_model."""
    return ModelConfig(
        coord_dim=coord_dim,
        crop_size=CROP_SIZE,
        feat_dim=16,
        seq_len=_SEQ_LEN,
        hidden_size=16,
        num_layers=1,
        d_model=16,
        nhead=2,
        depth=1,
        ffn_dim=32,
    )


def _input_for(model: BaseEstimator, config: ModelConfig) -> torch.Tensor:
    """Build the correct-rank random input for ``model`` (clip for temporal, crop otherwise)."""
    if model.temporal:
        return torch.rand(_BATCH, _SEQ_LEN, config.in_channels, CROP_SIZE, CROP_SIZE)
    return torch.rand(_BATCH, config.in_channels, CROP_SIZE, CROP_SIZE)


def test_registry_contains_all_three_models() -> None:
    """The registry exposes exactly the cnn / gru / transformer estimators."""
    assert {"cnn", "gru", "transformer"} <= set(MODEL_REGISTRY)


def test_build_model_unknown_name_raises() -> None:
    """An unregistered model name raises ``KeyError``."""
    with pytest.raises(KeyError):
        build_model("does_not_exist", _make_config(2))


@pytest.mark.parametrize("name", ["cnn", "gru", "transformer"])
@pytest.mark.parametrize("coord_dim", [2, 3])
def test_forward_shape(name: str, coord_dim: int) -> None:
    """Forward produces ``[B,21,D]`` for the CNN and ``[B,T,21,D]`` for temporal models."""
    config = _make_config(coord_dim)
    model = build_model(name, config)
    assert isinstance(model, BaseEstimator)

    inputs = _input_for(model, config)
    output = model(inputs)

    if model.temporal:
        assert tuple(output.shape) == (_BATCH, _SEQ_LEN, NUM_KEYPOINTS, coord_dim)
    else:
        assert tuple(output.shape) == (_BATCH, NUM_KEYPOINTS, coord_dim)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("name", ["cnn", "gru", "transformer"])
@pytest.mark.parametrize("coord_dim", [2, 3])
def test_temporal_flag_matches_input_rank(name: str, coord_dim: int) -> None:
    """The ``temporal`` class flag is True only for GRU/Transformer, False for the CNN."""
    model = build_model(name, _make_config(coord_dim))
    assert model.temporal == (name in {"gru", "transformer"})


@pytest.mark.parametrize("name", ["cnn", "gru", "transformer"])
@pytest.mark.parametrize("coord_dim", [2, 3])
def test_gradients_flow(name: str, coord_dim: int) -> None:
    """``loss.backward()`` populates finite gradients on every trainable parameter."""
    config = _make_config(coord_dim)
    model = build_model(name, config)
    model.train()

    inputs = _input_for(model, config)
    output = model(inputs)
    target = torch.zeros_like(output)
    loss = torch.nn.functional.mse_loss(output, target)
    assert torch.isfinite(loss)

    loss.backward()

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable
    for param in trainable:
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


@pytest.mark.parametrize("name", ["cnn", "gru", "transformer"])
def test_forward_under_inference_mode(name: str) -> None:
    """Forward runs under ``torch.inference_mode()`` without data-dependent control-flow errors."""
    config = _make_config(2)
    model = build_model(name, config)
    model.eval()
    inputs = _input_for(model, config)
    with torch.inference_mode():
        output = model(inputs)
    assert torch.isfinite(output).all()


def test_config_out_dim_and_frozen() -> None:
    """``out_dim`` is ``21 * D`` and the config is frozen (cannot mutate after construction)."""
    config = _make_config(3)
    assert config.out_dim == NUM_KEYPOINTS * 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.coord_dim = 2  # type: ignore[misc]
