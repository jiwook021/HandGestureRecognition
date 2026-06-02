"""Shared fixtures for the HOT3D hand-pose TRAINING test suite.

All fixtures are hermetic: they build tiny synthetic tensors from a frozen test :class:`ModelConfig`
and never read the real HOT3D dataset or import ``projectaria_tools``. The dummy-ONNX helper drives
the SAME export code path under test (``src.export_onnx.export_to_onnx``) so the train/infer ONNX
contract is exercised by the fixture itself.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

# Ensure the repo root (the parent of ``tests/``) is importable as ``src.*`` regardless of where
# pytest is invoked from.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.contracts import CROP_SIZE  # noqa: E402
from src.data.hot3d_dataset import SyntheticHot3dDataset  # noqa: E402
from src.export_onnx import export_to_onnx  # noqa: E402
from src.models.base import BaseEstimator, ModelConfig  # noqa: E402
from src.train import set_seed  # noqa: E402

# Tiny test sizing — small everywhere except crop_size (the synthetic dataset hardcodes CROP_SIZE
# and the crop/clip batch fixtures are pinned to 128). d_model % nhead must stay 0 for the
# Transformer, so nhead=2 divides d_model=16.
TEST_FEAT_DIM: int = 16
TEST_D_MODEL: int = 16
TEST_NHEAD: int = 2
TEST_HIDDEN_SIZE: int = 16
TEST_NUM_LAYERS: int = 1
TEST_DEPTH: int = 1
TEST_FFN_DIM: int = 32
TEST_SEQ_LEN: int = 4
TEST_BATCH: int = 2
TEST_SEED: int = 0


@pytest.fixture
def cfg() -> ModelConfig:
    """A small, frozen :class:`ModelConfig` shared across the unit tests (2D keypoints)."""
    return ModelConfig(
        coord_dim=2,
        crop_size=CROP_SIZE,
        feat_dim=TEST_FEAT_DIM,
        seq_len=TEST_SEQ_LEN,
        hidden_size=TEST_HIDDEN_SIZE,
        num_layers=TEST_NUM_LAYERS,
        d_model=TEST_D_MODEL,
        nhead=TEST_NHEAD,
        depth=TEST_DEPTH,
        ffn_dim=TEST_FFN_DIM,
    )


@pytest.fixture
def synthetic_dataset(cfg: ModelConfig) -> SyntheticHot3dDataset:
    """A hermetic synthetic dataset (no real data, no projectaria_tools) honoring the contract."""
    set_seed(TEST_SEED)
    return SyntheticHot3dDataset(num_samples=8, config=cfg, seed=TEST_SEED)


@pytest.fixture
def synthetic_crop_batch() -> torch.Tensor:
    """A single-frame crop batch ``[B, 3, 128, 128]`` in ``[0, 1]`` for the CNN."""
    set_seed(TEST_SEED)
    return torch.rand(TEST_BATCH, 3, CROP_SIZE, CROP_SIZE)


@pytest.fixture
def synthetic_clip_batch() -> torch.Tensor:
    """A temporal clip batch ``[B, T, 3, 128, 128]`` in ``[0, 1]`` for GRU / Transformer."""
    set_seed(TEST_SEED)
    return torch.rand(TEST_BATCH, TEST_SEQ_LEN, 3, CROP_SIZE, CROP_SIZE)


@pytest.fixture
def dummy_onnx_path(
    tmp_path: Path,
) -> Callable[[BaseEstimator, ModelConfig], str]:
    """Factory exporting a freshly-built (untrained) model to a tiny ``.onnx`` under ``tmp_path``.

    Returns a callable ``(model, config) -> str`` that runs ``src.export_onnx.export_to_onnx`` (the
    same code path under test) and yields the written ONNX file path. Using a factory lets a single
    test export several models to distinct files.
    """

    def _export(model: BaseEstimator, config: ModelConfig) -> str:
        destination = tmp_path / f"{type(model).__name__.lower()}.onnx"
        export_to_onnx(model, config, str(destination))
        return str(destination)

    return _export
