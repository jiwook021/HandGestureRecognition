"""Unit tests for the pose-provider bake-off abstraction (synthetic data only).

Every fast test here runs with NO external dataset and NO trained checkpoint: the
:class:`PoseProvider` Protocol is exercised with a trivial callable provider, the
:class:`TorchModelProvider` wraps a freshly-built (untrained) dummy model from
:func:`src.export_onnx.build_dummy_model`, and :func:`bench_provider` is driven over hand-built
synthetic :class:`BenchmarkSample`s. The GT-validity gate that drives the FreiHAND eval fallback is
unit-tested on BOTH branches (good vs. degenerate keypoints) so the fallback path is never
unexercised. Real-data tests are marked ``@pytest.mark.dataset`` and skip when the data is absent.

Fast CI: ``pytest tests/test_pose_provider.py -m "not dataset and not gpu"``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.benchmark.contracts import (
    DEFAULT_PCK_THRESHOLDS,
    NUM_KEYPOINTS,
    BenchmarkSample,
    crop_and_normalize_gt,
)
from src.benchmark.freihand_eval import (
    EVAL_SET_OFFICIAL,
    EVAL_SET_TRAIN_VAL,
    FreiHandEvalBenchmark,
    _eval_gt_is_valid,
)
from src.benchmark.pose_provider import (
    PoseProvider,
    TorchModelProvider,
    bench_provider,
    provider_predict_xyz,
)
from src.export_onnx import build_dummy_model

# --------------------------------------------------------------------------------------------- #
# Test sizing constants (no magic numbers)                                                       #
# --------------------------------------------------------------------------------------------- #
COORD_DIM_2D: int = 2
NUM_CHANNELS: int = 3
TEST_IMAGE_SIDE: int = 100  # synthetic full-image side
NEAR_CLUSTER_CENTER: float = 50.0  # where the in-crop keypoints cluster
TEST_NUM_SAMPLES: int = 5  # synthetic samples per bench
EVAL_SMOKE_LIMIT: int = 100  # real-data smoke sample cap
DATA_EXTERNAL: Path = Path(__file__).resolve().parent.parent / "data" / "external"
FREIHAND_ROOT: Path = DATA_EXTERNAL / "freihand"


# --------------------------------------------------------------------------------------------- #
# Synthetic builders                                                                             #
# --------------------------------------------------------------------------------------------- #
def _clustered_keypoints() -> np.ndarray:
    """``[21, 2]`` keypoints clustered near the image center (comfortably in-image)."""
    rng = np.random.default_rng(1)
    offsets = rng.uniform(-10.0, 10.0, size=(NUM_KEYPOINTS, COORD_DIM_2D)).astype(np.float32)
    return (NEAR_CLUSTER_CENTER + offsets).astype(np.float32)


def _synthetic_sample(seed: int) -> BenchmarkSample:
    """One model-ready :class:`BenchmarkSample` from a synthetic image + keypoints."""
    rng = np.random.default_rng(seed)
    image = rng.integers(
        0, 256, size=(TEST_IMAGE_SIDE, TEST_IMAGE_SIDE, NUM_CHANNELS), dtype=np.uint8
    )
    return crop_and_normalize_gt(image, _clustered_keypoints(), image_path=f"synthetic_{seed}.png")


def _synthetic_samples(count: int) -> list[BenchmarkSample]:
    """A deterministic list of distinct synthetic benchmark samples."""
    return [_synthetic_sample(seed) for seed in range(count)]


class _ConstantProvider:
    """A trivial provider returning a fixed keypoint grid — satisfies :class:`PoseProvider`."""

    def __init__(self, name: str = "constant") -> None:
        self.name = name

    def predict(self, sample: BenchmarkSample) -> np.ndarray:
        del sample  # fixed output, independent of the input sample
        return np.full((NUM_KEYPOINTS, COORD_DIM_2D), 0.5, dtype=np.float32)


# --------------------------------------------------------------------------------------------- #
# Protocol satisfaction                                                                          #
# --------------------------------------------------------------------------------------------- #
def test_callable_provider_satisfies_protocol() -> None:
    """A trivial class with ``name`` + ``predict`` is a structural :class:`PoseProvider`."""
    provider = _ConstantProvider()
    assert isinstance(provider, PoseProvider)
    pred = provider.predict(_synthetic_sample(0))
    assert pred.shape == (NUM_KEYPOINTS, COORD_DIM_2D)


def test_torch_provider_satisfies_protocol() -> None:
    """:class:`TorchModelProvider` is a :class:`PoseProvider` and exposes ``name``."""
    model, config = build_dummy_model("cnn", COORD_DIM_2D, None)
    provider = TorchModelProvider(model, config, name="cnn-dummy")
    assert isinstance(provider, PoseProvider)
    assert provider.name == "cnn-dummy"
    assert provider_predict_xyz(provider, _synthetic_sample(0)) is None
    assert provider_predict_xyz(_ConstantProvider(), _synthetic_sample(0)) is None


# --------------------------------------------------------------------------------------------- #
# TorchModelProvider.predict                                                                     #
# --------------------------------------------------------------------------------------------- #
def test_torch_provider_predict_shape() -> None:
    """A dummy CNN provider returns a ``[21, 2]`` float32 keypoint array.

    The dummy model is UNtrained (the keypoint head has no output activation), so the predicted
    values are unbounded — only the shape/dtype contract is asserted here. The ``[0, 1]`` range is a
    ground-truth invariant, not a prediction invariant.
    """
    model, config = build_dummy_model("cnn", COORD_DIM_2D, None)
    provider = TorchModelProvider(model, config, name="cnn-dummy")
    pred = provider.predict(_synthetic_sample(0))
    assert pred.shape == (NUM_KEYPOINTS, COORD_DIM_2D)
    assert pred.dtype == np.float32


# --------------------------------------------------------------------------------------------- #
# bench_provider                                                                                 #
# --------------------------------------------------------------------------------------------- #
def test_bench_provider_writes_metric_json(tmp_path: Path) -> None:
    """``bench_provider`` writes a metrics JSON with pck keys + mpjpe + fps for a dummy provider."""
    samples = _synthetic_samples(TEST_NUM_SAMPLES)
    out_json = tmp_path / "bench.json"
    out_overlay = tmp_path / "overlay.png"

    metrics = bench_provider(
        provider=_ConstantProvider(name="const"),
        samples=samples,
        pck_thresholds=DEFAULT_PCK_THRESHOLDS,
        max_samples=TEST_NUM_SAMPLES,
        out_json=str(out_json),
        out_overlay=str(out_overlay),
        dataset="synthetic",
    )

    assert out_json.is_file()
    assert out_overlay.is_file()
    on_disk = json.loads(out_json.read_text(encoding="utf-8"))
    assert on_disk == metrics
    assert metrics["model_name"] == "const"
    assert metrics["dataset"] == "synthetic"
    assert metrics["num_samples"] == TEST_NUM_SAMPLES
    assert set(metrics["pck"].keys()) == {str(t) for t in DEFAULT_PCK_THRESHOLDS}
    assert "mpjpe" in metrics
    assert "fps" in metrics
    assert metrics["fps"] >= 0.0


def test_bench_provider_torch_matches_contract(tmp_path: Path) -> None:
    """A torch provider benchmarks end-to-end and yields a valid metrics dict."""
    model, config = build_dummy_model("cnn", COORD_DIM_2D, None)
    provider = TorchModelProvider(model, config, name="cnn")
    metrics = bench_provider(
        provider=provider,
        samples=_synthetic_samples(TEST_NUM_SAMPLES),
        pck_thresholds=DEFAULT_PCK_THRESHOLDS,
        max_samples=TEST_NUM_SAMPLES,
        out_json=str(tmp_path / "cnn.json"),
        out_overlay=None,
        dataset="synthetic",
    )
    assert metrics["model_name"] == "cnn"
    assert float(metrics["mpjpe"]) >= 0.0


def test_bench_provider_empty_raises() -> None:
    """An empty sample iterable raises ``ValueError`` (nothing to score)."""
    with pytest.raises(ValueError, match="no samples"):
        bench_provider(
            provider=_ConstantProvider(),
            samples=[],
            pck_thresholds=DEFAULT_PCK_THRESHOLDS,
            max_samples=TEST_NUM_SAMPLES,
            out_json="unused.json",
        )


def test_bench_provider_rejects_bad_prediction_shape(tmp_path: Path) -> None:
    """A provider returning the wrong shape is rejected with a clear error."""

    class _BadProvider:
        name = "bad"

        def predict(self, sample: BenchmarkSample) -> np.ndarray:
            del sample
            return np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="keypoints"):
        bench_provider(
            provider=_BadProvider(),
            samples=_synthetic_samples(TEST_NUM_SAMPLES),
            pck_thresholds=DEFAULT_PCK_THRESHOLDS,
            max_samples=TEST_NUM_SAMPLES,
            out_json=str(tmp_path / "bad.json"),
        )


# --------------------------------------------------------------------------------------------- #
# Eval GT-validity gate (BOTH branches — drives the FreiHAND fallback)                           #
# --------------------------------------------------------------------------------------------- #
def test_eval_gt_valid_for_real_hand_spread() -> None:
    """Samples whose GT spreads over the crop are judged valid."""
    samples = _synthetic_samples(TEST_NUM_SAMPLES)
    assert _eval_gt_is_valid(samples) is True


def test_eval_gt_invalid_for_degenerate_keypoints() -> None:
    """Placeholder GT collapsed to a single point is judged invalid (trips the fallback)."""
    crop = np.zeros((128, 128, NUM_CHANNELS), dtype=np.uint8)
    collapsed = np.full((NUM_KEYPOINTS, COORD_DIM_2D), 0.5, dtype=np.float32)
    visibility = np.ones(NUM_KEYPOINTS, dtype=np.float32)
    degenerate = [
        BenchmarkSample(crop, collapsed, visibility, f"deg_{i}.png")
        for i in range(TEST_NUM_SAMPLES)
    ]
    assert _eval_gt_is_valid(degenerate) is False


def test_eval_gt_invalid_for_empty_list() -> None:
    """No probes -> not valid (defensive default)."""
    assert _eval_gt_is_valid([]) is False


def test_choose_eval_set_falls_back_on_all_zero_xyz() -> None:
    """All-zero (withheld) eval GT short-circuits to the fallback WITHOUT projecting nan/crashing.

    Built via ``object.__new__`` so the decision logic is exercised with no disk I/O; only the
    attributes :meth:`_choose_eval_set` reads are populated. All-zero xyz would project to ``nan``
    pixels and crash :func:`crop_and_normalize_gt`, so the short-circuit must fire first.
    """
    benchmark = object.__new__(FreiHandEvalBenchmark)
    benchmark._xyz = np.zeros((4, NUM_KEYPOINTS, 3), dtype=np.float64)
    benchmark._eval_length = 4
    assert benchmark._choose_eval_set() == EVAL_SET_TRAIN_VAL


def test_choose_eval_set_falls_back_on_non_finite_xyz() -> None:
    """Non-finite eval GT also trips the fallback before any projection is attempted."""
    benchmark = object.__new__(FreiHandEvalBenchmark)
    xyz = np.ones((4, NUM_KEYPOINTS, 3), dtype=np.float64)
    xyz[0, 0, 0] = np.nan
    benchmark._xyz = xyz
    benchmark._eval_length = 4
    assert benchmark._choose_eval_set() == EVAL_SET_TRAIN_VAL


# --------------------------------------------------------------------------------------------- #
# Real-data smoke (skips without FreiHAND on disk)                                               #
# --------------------------------------------------------------------------------------------- #
@pytest.mark.dataset
def test_freihand_eval_real_smoke(tmp_path: Path) -> None:
    """Load the held-out eval set, render the check overlay, and bench the CNN checkpoint."""
    if not (FREIHAND_ROOT / "evaluation_xyz.json").is_file():
        pytest.skip("FreiHAND evaluation data not present")
    benchmark = FreiHandEvalBenchmark(data_root=FREIHAND_ROOT, limit=EVAL_SMOKE_LIMIT)
    benchmark.render_check_overlay(output_path=tmp_path / "eval_check.png")
    assert benchmark.eval_set_used in {EVAL_SET_OFFICIAL, "freihand_train_val_holdout"}
    assert len(benchmark) > 0
    first = benchmark[0]
    assert first.crop_bgr.shape[0] == first.crop_bgr.shape[1]
