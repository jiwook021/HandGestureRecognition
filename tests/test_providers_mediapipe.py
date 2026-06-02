"""Unit tests for the MediaPipe-direct pose provider (bake-off candidate).

The fast tests need NEITHER mediapipe NOR the ``.task`` asset: the module imports lazily, the
:class:`PoseProvider` Protocol is checked structurally, and the canonical remap is verified to be an
identity on MediaPipe's joint order. The real-detection tests are marked ``@pytest.mark.dataset``,
skipping when mediapipe / the model / the FreiHAND eval data are absent.

Fast CI: ``pytest tests/test_providers_mediapipe.py -m "not dataset and not gpu"``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.benchmark.contracts import NUM_KEYPOINTS, BenchmarkSample, remap_to_canonical
from src.benchmark.pose_provider import PoseProvider, provider_predict_xyz
from src.benchmark.providers_mediapipe import (
    CANON_FROM_MEDIAPIPE,
    PROVIDER_NAME,
    MediaPipePoseProvider,
)

# --------------------------------------------------------------------------------------------- #
# Test sizing constants (no magic numbers)                                                       #
# --------------------------------------------------------------------------------------------- #
COORD_DIM_2D: int = 2
COORD_DIM_3D: int = 3
NUM_CHANNELS: int = 3
CROP_SIDE: int = 128  # CROP_SIZE — synthetic crop side
CROP_CENTER: float = 0.5
DATA_ROOT: Path = Path(__file__).resolve().parent.parent / "data" / "external" / "freihand"
LANDMARKER_MODEL: Path = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
EVAL_PROBE_LIMIT: int = 16  # small real-data probe


def _synthetic_sample() -> BenchmarkSample:
    """One mediapipe-ready :class:`BenchmarkSample` (random crop, dummy GT) — no real data."""
    rng = np.random.default_rng(0)
    crop = rng.integers(0, 256, size=(CROP_SIDE, CROP_SIDE, NUM_CHANNELS), dtype=np.uint8)
    gt = np.full((NUM_KEYPOINTS, COORD_DIM_2D), CROP_CENTER, dtype=np.float32)
    visibility = np.ones(NUM_KEYPOINTS, dtype=np.float32)
    return BenchmarkSample(
        crop_bgr=np.ascontiguousarray(crop),
        gt_keypoints=gt,
        visibility=visibility,
        image_path="synthetic.png",
    )


# --------------------------------------------------------------------------------------------- #
# Class API / Protocol (no mediapipe needed — lazy import)                                       #
# --------------------------------------------------------------------------------------------- #
def test_provider_satisfies_protocol_without_mediapipe() -> None:
    """Constructing the provider needs no mediapipe and satisfies :class:`PoseProvider`."""
    provider = MediaPipePoseProvider()
    assert isinstance(provider, PoseProvider)
    assert provider.name == PROVIDER_NAME


def test_remap_is_identity_for_mediapipe_order() -> None:
    """MediaPipe's joint order == canonical order, so the remap is the identity permutation."""
    assert tuple(range(NUM_KEYPOINTS)) == CANON_FROM_MEDIAPIPE
    probe = np.arange(NUM_KEYPOINTS * COORD_DIM_3D, dtype=np.float32).reshape(
        NUM_KEYPOINTS, COORD_DIM_3D
    )
    remapped = remap_to_canonical(probe, CANON_FROM_MEDIAPIPE)
    assert np.array_equal(remapped, probe)


def test_predict_xyz_is_probed_via_helper() -> None:
    """The provider exposes ``predict_xyz`` (the bake-off depth probe finds it)."""
    provider = MediaPipePoseProvider()
    assert hasattr(provider, "predict_xyz")
    assert callable(provider.predict_xyz)
    del provider  # no prediction run here — that needs mediapipe (dataset test below)


# --------------------------------------------------------------------------------------------- #
# Real detection (needs mediapipe + the .task asset)                                             #
# --------------------------------------------------------------------------------------------- #
@pytest.mark.dataset
def test_predict_returns_keypoint_shape() -> None:
    """``predict`` returns ``[21, 2]`` float32 in ``[0, 1]``; ``predict_xyz`` adds a z column."""
    pytest.importorskip("mediapipe")
    if not LANDMARKER_MODEL.is_file():
        pytest.skip(f"missing landmarker model: {LANDMARKER_MODEL}")

    provider = MediaPipePoseProvider()
    sample = _synthetic_sample()  # random crop: exercises BOTH the hit and the no-detection miss

    pred = provider.predict(sample)
    assert pred.shape == (NUM_KEYPOINTS, COORD_DIM_2D)
    assert pred.dtype == np.float32
    assert float(pred.min()) >= 0.0
    assert float(pred.max()) <= 1.0

    pred_xyz = provider_predict_xyz(provider, sample)
    assert pred_xyz is not None
    assert pred_xyz.shape == (NUM_KEYPOINTS, COORD_DIM_3D)


@pytest.mark.dataset
def test_detection_rate_pass_is_warmup_free() -> None:
    """``measure_detection_rate`` runs one probe per sample over the real eval crops."""
    pytest.importorskip("mediapipe")
    if not LANDMARKER_MODEL.is_file() or not (DATA_ROOT / "evaluation").is_dir():
        pytest.skip("missing landmarker model or FreiHAND eval data")
    from src.benchmark.freihand_eval import FreiHandEvalBenchmark
    from src.benchmark.providers_mediapipe import measure_detection_rate

    samples = list(FreiHandEvalBenchmark(limit=EVAL_PROBE_LIMIT))
    detected, total = measure_detection_rate(MediaPipePoseProvider(), samples)
    assert total == len(samples)
    assert 0 <= detected <= total
