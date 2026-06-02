"""Pose-worker inference latency benchmark on a dummy ONNX model.

Follows ``handgesture-train/python-testing-standards.md`` (the inference benchmark section): build a
tiny **untrained** dummy CNN, export it to ONNX through ``src/export_onnx.py`` (the same export code
path the rest of the suite uses), then time :meth:`PoseWorker.infer` over many runs. We report
median / p95 latency (ms) and throughput (FPS), write a JSON report, and assert the median stays
under a deliberately loose budget -- a guardrail, not a tight SLA.

The benchmark calls ``infer()`` directly on a real ``[CROP_SIZE, CROP_SIZE, 3]`` BGR crop, so it
never routes through the ZMQ crop path (which, in this build, cannot decode a wire crop -- see
``tests/test_pipeline_e2e.py``). This isolates pure ONNX-Runtime inference latency.

Run: ``python3 -m pytest tests/benchmark/test_infer_bench.py -m benchmark -q``
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import pytest

from src.contracts import CROP_SIZE, NUM_KEYPOINTS
from src.export_onnx import build_dummy_model, export_to_onnx
from src.inference.infer_server import PoseWorker

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers)                                                            #
# --------------------------------------------------------------------------------------------- #
MODEL_NAME_CNN: str = "cnn"
BENCH_COORD_DIM: int = 2
WARMUP_RUNS: int = 5
MEASURE_RUNS: int = 50
PERCENTILE_P95: float = 95.0
MS_PER_S: float = 1000.0
# Loose budget: generous enough not to flake on slow CPU-only CI. Reported, then asserted.
MAX_LATENCY_MS: float = 250.0
REPORT_FILENAME: str = "infer_bench.json"
PIXEL_MAX: int = 255


def _build_dummy_onnx(tmp_path: Path) -> str:
    """Export a freshly-built (untrained) CNN to a dummy ONNX and return its path."""
    model, config = build_dummy_model(MODEL_NAME_CNN, coord_dim=BENCH_COORD_DIM, seq_len=None)
    onnx_path = tmp_path / "dummy_cnn.onnx"
    export_to_onnx(model, config, str(onnx_path))
    return str(onnx_path)


def _make_worker(onnx_path: str) -> PoseWorker:
    """Construct a control-free PoseWorker and load the ONNX session."""
    worker = PoseWorker(
        onnx_path=onnx_path,
        temporal=False,
        coord_dim=BENCH_COORD_DIM,
        enable_control=False,
    )
    worker.load_model()
    return worker


def _random_crop() -> np.ndarray:
    """A real ``[CROP_SIZE, CROP_SIZE, 3]`` uint8 BGR crop the worker can preprocess."""
    return (np.random.rand(CROP_SIZE, CROP_SIZE, 3) * PIXEL_MAX).astype(np.uint8)


@pytest.mark.benchmark
def test_infer_latency_benchmark(tmp_path: Path) -> None:
    """Measure pose-worker inference latency on a dummy ONNX and assert a loose median budget."""
    onnx_path = _build_dummy_onnx(tmp_path)
    worker = _make_worker(onnx_path)
    crop = _random_crop()

    # Sanity: the inference path actually produces the pinned flat keypoint vector.
    keypoints = worker.infer(crop)
    assert len(keypoints) == NUM_KEYPOINTS * BENCH_COORD_DIM, (
        f"expected {NUM_KEYPOINTS * BENCH_COORD_DIM} coords, got {len(keypoints)}"
    )

    for _ in range(WARMUP_RUNS):
        worker.infer(crop)

    latencies_ms: list[float] = []
    for _ in range(MEASURE_RUNS):
        start = time.perf_counter()
        worker.infer(crop)
        latencies_ms.append((time.perf_counter() - start) * MS_PER_S)

    latencies_ms.sort()
    median_ms = statistics.median(latencies_ms)
    p95_ms = float(np.percentile(np.asarray(latencies_ms), PERCENTILE_P95))
    mean_ms = statistics.fmean(latencies_ms)
    fps = MS_PER_S / median_ms if median_ms > 0 else float("inf")

    report = {
        "model": MODEL_NAME_CNN,
        "coord_dim": BENCH_COORD_DIM,
        "crop_size": CROP_SIZE,
        "warmup_runs": WARMUP_RUNS,
        "measure_runs": MEASURE_RUNS,
        "median_ms": round(median_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "mean_ms": round(mean_ms, 4),
        "fps": round(fps, 2),
        "max_latency_budget_ms": MAX_LATENCY_MS,
    }
    report_path = tmp_path / REPORT_FILENAME
    report_path.write_text(json.dumps(report, indent=2))

    # Guardrail (loose, not a tight SLA): the benchmark measures and reports first, then asserts.
    assert median_ms <= MAX_LATENCY_MS, (
        f"median inference latency {median_ms:.2f}ms exceeds budget {MAX_LATENCY_MS}ms; "
        f"report: {report}"
    )
