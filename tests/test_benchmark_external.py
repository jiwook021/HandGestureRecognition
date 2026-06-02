"""Unit tests for the external human-hand benchmark harness (synthetic data only).

Every test here runs with NO external dataset and NO trained checkpoint: contracts are exercised
on hand-built numpy images/keypoints, and ``run_benchmark`` is driven through a freshly-built
(untrained) dummy model from :func:`src.export_onnx.build_dummy_model`. Tests that would need the
real FreiHAND / Ultralytics data on disk are marked ``@pytest.mark.dataset`` and skip when the
data dir is absent.

Fast CI: ``pytest -m "not dataset and not gpu and not benchmark"``.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.benchmark import external_eval
from src.benchmark.contracts import (
    CANON_FROM_FREIHAND,
    CANON_FROM_ULTRALYTICS,
    DEFAULT_PCK_THRESHOLDS,
    NUM_KEYPOINTS,
    BenchmarkSample,
    MetricResult,
    crop_and_normalize_gt,
    metric_result_to_dict,
    remap_to_canonical,
)
from src.benchmark.external_eval import run_benchmark
from src.contracts import CROP_SIZE
from src.export_onnx import build_dummy_model

# --------------------------------------------------------------------------------------------- #
# Test sizing constants (no magic numbers)                                                       #
# --------------------------------------------------------------------------------------------- #
COORD_DIM_2D: int = 2
NUM_CHANNELS: int = 3
TEST_IMAGE_SIDE: int = 100  # square synthetic full-image side in pixels
NEAR_CLUSTER_CENTER: float = 50.0  # where the in-crop keypoints cluster
FAR_KEYPOINT_COORD: float = 500.0  # well beyond the image -> forced out of crop
TEST_NUM_SAMPLES: int = 5  # synthetic BenchmarkSamples fed to run_benchmark
TEST_SEQ_LEN: int = 8  # temporal clip length for the gru sliding-window path
NORM_TOL: float = 1e-6  # tolerance for normalized-range / perfect-prediction asserts
DATA_EXTERNAL: Path = Path(__file__).resolve().parent.parent / "data" / "external"


# --------------------------------------------------------------------------------------------- #
# Synthetic builders                                                                             #
# --------------------------------------------------------------------------------------------- #
def _synthetic_image() -> np.ndarray:
    """A deterministic non-blank ``[100, 100, 3]`` uint8 BGR image."""
    rng = np.random.default_rng(0)
    return rng.integers(
        0, 256, size=(TEST_IMAGE_SIDE, TEST_IMAGE_SIDE, NUM_CHANNELS), dtype=np.uint8
    )


def _clustered_keypoints() -> np.ndarray:
    """``[21, 2]`` keypoints clustered near the image center (all comfortably in-image)."""
    rng = np.random.default_rng(1)
    offsets = rng.uniform(-10.0, 10.0, size=(NUM_KEYPOINTS, COORD_DIM_2D)).astype(np.float32)
    return (NEAR_CLUSTER_CENTER + offsets).astype(np.float32)


def _synthetic_sample(seed: int) -> BenchmarkSample:
    """Build one model-ready :class:`BenchmarkSample` from a synthetic image + keypoints."""
    rng = np.random.default_rng(seed)
    image = rng.integers(
        0, 256, size=(TEST_IMAGE_SIDE, TEST_IMAGE_SIDE, NUM_CHANNELS), dtype=np.uint8
    )
    keypoints = _clustered_keypoints()
    return crop_and_normalize_gt(image, keypoints, image_path=f"synthetic_{seed}.png")


def _synthetic_samples(count: int) -> list[BenchmarkSample]:
    """A deterministic list of distinct synthetic benchmark samples."""
    return [_synthetic_sample(seed) for seed in range(count)]


# --------------------------------------------------------------------------------------------- #
# contracts.crop_and_normalize_gt                                                                #
# --------------------------------------------------------------------------------------------- #
def test_crop_and_normalize_gt_shapes_and_range() -> None:
    """The crop is ``[128, 128, 3]`` uint8 and every gt coord lands in ``[0, 1]``."""
    image = _synthetic_image()
    keypoints = _clustered_keypoints()

    sample = crop_and_normalize_gt(image, keypoints)

    assert sample.crop_bgr.shape == (CROP_SIZE, CROP_SIZE, NUM_CHANNELS)
    assert sample.crop_bgr.dtype == np.uint8
    assert sample.gt_keypoints.shape == (NUM_KEYPOINTS, COORD_DIM_2D)
    assert float(sample.gt_keypoints.min()) >= 0.0 - NORM_TOL
    assert float(sample.gt_keypoints.max()) <= 1.0 + NORM_TOL


def test_crop_and_normalize_gt_out_of_crop_keypoint_is_invisible() -> None:
    """A visible keypoint placed beyond the image bounds is forced to visibility 0.

    The crop box is the tight bbox over the *visible* keypoints, padded then clamped to the image
    border. A keypoint far outside the image normalizes to > 1 against the clamped box, so the
    harness must drop its visibility to 0 (while every clustered in-image keypoint stays visible).
    """
    image = _synthetic_image()
    keypoints = _clustered_keypoints()
    far_index = 5
    keypoints[far_index] = (FAR_KEYPOINT_COORD, FAR_KEYPOINT_COORD)

    # All keypoints (including the far one) start visible: the ONLY reason it becomes invisible is
    # the geometric out-of-crop test, not a pre-set flag.
    visibility = np.ones(NUM_KEYPOINTS, dtype=np.float32)

    sample = crop_and_normalize_gt(image, keypoints, visibility=visibility)

    assert sample.visibility[far_index] == 0.0
    # The clustered in-image keypoints remain visible (the test would be vacuous otherwise).
    in_crop = np.delete(np.arange(NUM_KEYPOINTS), far_index)
    assert np.all(sample.visibility[in_crop] == 1.0)
    # Range invariant still holds after the out-of-crop clamp.
    assert float(sample.gt_keypoints.min()) >= 0.0 - NORM_TOL
    assert float(sample.gt_keypoints.max()) <= 1.0 + NORM_TOL


# --------------------------------------------------------------------------------------------- #
# contracts.remap_to_canonical + permutation tables                                             #
# --------------------------------------------------------------------------------------------- #
def test_remap_to_canonical_identity_is_noop() -> None:
    """Remapping with the identity permutation returns the keypoints unchanged."""
    keypoints = _clustered_keypoints()
    identity = tuple(range(NUM_KEYPOINTS))

    remapped = remap_to_canonical(keypoints, identity)

    assert np.array_equal(remapped, keypoints)


def test_remap_to_canonical_known_permutation_reorders() -> None:
    """``canonical[i] = source[perm[i]]`` — a known swap reorders rows exactly."""
    keypoints = np.arange(NUM_KEYPOINTS * COORD_DIM_2D, dtype=np.float32).reshape(
        NUM_KEYPOINTS, COORD_DIM_2D
    )
    perm = list(range(NUM_KEYPOINTS))
    perm[0], perm[1] = perm[1], perm[0]  # swap the first two joints

    remapped = remap_to_canonical(keypoints, tuple(perm))

    assert np.array_equal(remapped[0], keypoints[1])
    assert np.array_equal(remapped[1], keypoints[0])
    assert np.array_equal(remapped[2:], keypoints[2:])


@pytest.mark.parametrize("table", [CANON_FROM_FREIHAND, CANON_FROM_ULTRALYTICS])
def test_canon_tables_are_valid_permutations(table: tuple[int, ...]) -> None:
    """Each ``CANON_FROM_*`` table is a permutation of ``range(21)``."""
    assert sorted(table) == list(range(NUM_KEYPOINTS))


# --------------------------------------------------------------------------------------------- #
# contracts.metric_result_to_dict                                                               #
# --------------------------------------------------------------------------------------------- #
def test_metric_result_to_dict_json_round_trips() -> None:
    """A MetricResult serializes to a JSON-dumpable dict with string-keyed PCK."""
    result: MetricResult = {
        "model_name": "cnn",
        "dataset": "synthetic",
        "num_samples": 3,
        "pck": {0.05: 0.5, 0.10: 0.75, 0.20: 1.0},
        "mpjpe": 0.123,
        "latency_ms_median": 1.5,
        "latency_ms_p95": 2.0,
        "fps": 660.0,
    }

    serializable = metric_result_to_dict(result)
    encoded = json.dumps(serializable)
    decoded = json.loads(encoded)

    assert decoded["model_name"] == "cnn"
    assert decoded["num_samples"] == 3
    # float dict keys become strings so json can encode them.
    assert decoded["pck"]["0.05"] == 0.5
    assert decoded["pck"]["0.2"] == 1.0
    assert decoded["mpjpe"] == pytest.approx(0.123)


# --------------------------------------------------------------------------------------------- #
# external_eval.run_benchmark — end to end on a dummy model                                      #
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("model_name", ["cnn", "gru"])
def test_run_benchmark_end_to_end(model_name: str) -> None:
    """run_benchmark returns a well-formed MetricResult for a single-frame AND a temporal model.

    ``gru`` exercises the sliding-window clip path (a single crop replicated to ``seq_len`` and the
    last timestep scored), so both the CNN and temporal branches of ``_predict_keypoints_xy`` run.
    """
    model, config = build_dummy_model(model_name, COORD_DIM_2D, TEST_SEQ_LEN)
    samples = _synthetic_samples(TEST_NUM_SAMPLES)

    result, overlays = run_benchmark(
        model=model,
        config=config,
        samples=samples,
        pck_thresholds=DEFAULT_PCK_THRESHOLDS,
        device="cpu",
        max_samples=TEST_NUM_SAMPLES,
    )

    assert result["num_samples"] == TEST_NUM_SAMPLES
    assert tuple(result["pck"].keys()) == DEFAULT_PCK_THRESHOLDS
    for value in result["pck"].values():
        assert 0.0 <= value <= 1.0
    assert np.isfinite(result["mpjpe"])
    assert result["mpjpe"] >= 0.0
    assert result["fps"] > 0.0
    assert result["latency_ms_median"] >= 0.0
    assert len(overlays) == TEST_NUM_SAMPLES
    for crop_bgr, gt_xy, pred_xy in overlays:
        assert crop_bgr.shape == (CROP_SIZE, CROP_SIZE, NUM_CHANNELS)
        assert gt_xy.shape == (NUM_KEYPOINTS, COORD_DIM_2D)
        assert pred_xy.shape == (NUM_KEYPOINTS, COORD_DIM_2D)


def test_run_benchmark_max_samples_caps_evaluation() -> None:
    """``max_samples`` caps how many samples are scored even when more are supplied."""
    model, config = build_dummy_model("cnn", COORD_DIM_2D, None)
    samples = _synthetic_samples(TEST_NUM_SAMPLES)
    cap = TEST_NUM_SAMPLES - 2

    result, _ = run_benchmark(
        model=model,
        config=config,
        samples=samples,
        pck_thresholds=DEFAULT_PCK_THRESHOLDS,
        device="cpu",
        max_samples=cap,
    )

    assert result["num_samples"] == cap


def test_run_benchmark_empty_samples_raises() -> None:
    """An empty sample iterable is rejected (nothing to evaluate)."""
    model, config = build_dummy_model("cnn", COORD_DIM_2D, None)

    with pytest.raises(ValueError, match="no samples"):
        run_benchmark(
            model=model,
            config=config,
            samples=[],
            pck_thresholds=DEFAULT_PCK_THRESHOLDS,
            device="cpu",
            max_samples=TEST_NUM_SAMPLES,
        )


def test_run_benchmark_perfect_prediction_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """At the perfect-prediction limit (pred == gt), PCK == 1.0 everywhere and MPJPE == 0.

    ``_predict_keypoints_xy`` is monkeypatched to return each sample's ground-truth keypoints, so
    the metric math is checked at its exact optimum. All samples share one gt array, so the fake
    can return it regardless of which crop it is handed (warmup included).
    """
    model, config = build_dummy_model("cnn", COORD_DIM_2D, None)

    # One shared gt so the fake predictor needs no per-crop lookup.
    image = _synthetic_image()
    keypoints = _clustered_keypoints()
    shared = crop_and_normalize_gt(image, keypoints)
    samples = [
        BenchmarkSample(
            crop_bgr=shared.crop_bgr.copy(),
            gt_keypoints=shared.gt_keypoints.copy(),
            visibility=shared.visibility.copy(),
            image_path=f"perfect_{index}.png",
        )
        for index in range(TEST_NUM_SAMPLES)
    ]
    gt_xy = shared.gt_keypoints.astype(np.float32)

    def _fake_predict(model_, config_, crop_chw, device):  # type: ignore[no-untyped-def]
        return gt_xy.copy()

    monkeypatch.setattr(external_eval, "_predict_keypoints_xy", _fake_predict)

    result, _ = run_benchmark(
        model=model,
        config=config,
        samples=samples,
        pck_thresholds=DEFAULT_PCK_THRESHOLDS,
        device="cpu",
        max_samples=TEST_NUM_SAMPLES,
    )

    for value in result["pck"].values():
        assert value == pytest.approx(1.0, abs=NORM_TOL)
    assert result["mpjpe"] == pytest.approx(0.0, abs=NORM_TOL)


# --------------------------------------------------------------------------------------------- #
# Adapters — parsing path (no marker) and full construction (dataset-gated)                      #
# --------------------------------------------------------------------------------------------- #
def test_freihand_projection_pinhole_no_data() -> None:
    """The FreiHAND pinhole projection maps a unit-depth point to the principal point.

    This covers FreiHAND's pure projection helper without constructing ``FreiHandBenchmark`` (whose
    ``__init__`` asserts the full 32560-sample annotation count, so a tiny fixture can't build it).
    """
    from src.benchmark.freihand_dataset import project_keypoints_to_pixels

    focal = 200.0
    cx, cy = 64.0, 48.0
    intrinsics = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    # All joints at unit depth on the optical axis -> every pixel is the principal point.
    xyz = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float64)
    xyz[:, 2] = 1.0

    uv = project_keypoints_to_pixels(xyz, intrinsics)

    assert uv.shape == (NUM_KEYPOINTS, COORD_DIM_2D)
    assert np.allclose(uv[:, 0], cx)
    assert np.allclose(uv[:, 1], cy)


def test_ultralytics_adapter_parses_synthetic_fixture(tmp_path: Path) -> None:
    """A tiny synthetic Ultralytics fixture (one image + one 68-field label) parses to one sample.

    The Ultralytics adapter has no annotation-count gate, so a single-image/single-label fixture
    exercises the full YOLO-pose parsing + crop path without touching ``data/external``.
    """
    from src.benchmark.ultralytics_dataset import UltralyticsHandBenchmark

    split = "val"
    images_dir = tmp_path / "images" / split
    labels_dir = tmp_path / "labels" / split
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    rng = np.random.default_rng(2)
    image = rng.integers(
        0, 256, size=(TEST_IMAGE_SIDE, TEST_IMAGE_SIDE, NUM_CHANNELS), dtype=np.uint8
    )
    assert cv2.imwrite(str(images_dir / "IMG_0001.jpg"), image)

    # YOLO-pose line: class cx cy w h, then 21 * (px, py, v). Coords normalized to [0, 1].
    box = [0, 0.5, 0.5, 0.4, 0.4]
    keypoint_fields: list[float] = []
    for index in range(NUM_KEYPOINTS):
        px = 0.4 + 0.005 * index  # clustered, all in-image
        py = 0.4 + 0.005 * index
        keypoint_fields.extend([px, py, 2.0])  # v=2 -> labelled-visible
    fields = box + keypoint_fields
    label_line = " ".join(str(value) for value in fields)
    (labels_dir / "IMG_0001.txt").write_text(label_line + "\n", encoding="utf-8")

    adapter = UltralyticsHandBenchmark(dataset_root=tmp_path, split=split)
    produced = list(adapter.samples())

    assert len(produced) == 1
    sample = produced[0]
    assert sample.crop_bgr.shape == (CROP_SIZE, CROP_SIZE, NUM_CHANNELS)
    assert sample.gt_keypoints.shape == (NUM_KEYPOINTS, COORD_DIM_2D)
    assert float(sample.gt_keypoints.min()) >= 0.0 - NORM_TOL
    assert float(sample.gt_keypoints.max()) <= 1.0 + NORM_TOL
    assert np.all(sample.visibility == 1.0)  # every keypoint was labelled v=2


@pytest.mark.dataset
def test_freihand_adapter_constructs_with_real_data() -> None:
    """Full FreiHAND construction over the real annotations (skipped without the dataset)."""
    from src.benchmark.freihand_dataset import FreiHandBenchmark

    data_root = DATA_EXTERNAL / "freihand"
    if not (data_root / "training_xyz.json").exists():
        pytest.skip("FreiHAND dataset not present under data/external/freihand")

    benchmark = FreiHandBenchmark(data_root, split="train", limit=2)
    assert len(benchmark) <= 2
    sample = benchmark[0]
    assert sample.crop_bgr.shape == (CROP_SIZE, CROP_SIZE, NUM_CHANNELS)


@pytest.mark.dataset
def test_ultralytics_adapter_constructs_with_real_data() -> None:
    """Full Ultralytics construction over the real split (skipped without the dataset)."""
    from src.benchmark.ultralytics_dataset import UltralyticsHandBenchmark

    data_root = DATA_EXTERNAL / "ultralytics_handkeypoints"
    if not (data_root / "labels").exists():
        pytest.skip("Ultralytics dataset not present under data/external/ultralytics_handkeypoints")

    benchmark = UltralyticsHandBenchmark(dataset_root=data_root, split="val", limit=2)
    samples = list(benchmark.samples())
    assert len(samples) <= 2
