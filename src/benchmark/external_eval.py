"""Evaluate a trained HOT3D hand-pose model on an external human-hand benchmark dataset.

This is the runner that ties the benchmark adapters (FreiHAND, Ultralytics hand-keypoints) to the
trained estimators. An adapter yields :class:`~src.benchmark.contracts.BenchmarkSample` objects —
each a model-ready ``CROP_SIZE x CROP_SIZE`` BGR crop plus crop-relative ``[0, 1]`` ground-truth
keypoints (same coordinate space the keypoint head regresses in). The runner preprocesses each crop
exactly as the live pose worker does (:func:`~src.inference.infer_server.preprocess_crop`), runs the
model, and accumulates PCK / MPJPE / latency / FPS into a
:class:`~src.benchmark.contracts.MetricResult`.

The temporal path mirrors the live sliding-window worker: a single benchmark crop is replicated
``seq_len`` times into a clip ``[1, seq_len, 3, S, S]`` and only the LAST timestep's keypoints are
scored, so the GRU / Transformer are evaluated through the same input convention they stream on.

Separation of concerns: :func:`run_benchmark` is pure compute — it returns the
:class:`MetricResult` plus a small list of overlay tuples and writes NOTHING. All file I/O (the
prediction-overlay PNG, the metrics JSON, the summary log line) lives in :func:`main`, so the
function is safe to drive from a unit test with synthetic samples and a dummy model.

The benchmark adapters are imported lazily inside :func:`main` (never at module top level) so this
module imports cleanly even if an adapter file is missing or broken. The ``--dataset`` flag selects
the adapter by name at runtime.

CLI::

    python -m src.benchmark.external_eval --model gru \
        --checkpoint checkpoints/gru/model.pt --dataset freihand --limit 500
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

from src.benchmark.contracts import (
    DEFAULT_PCK_THRESHOLDS,
    NUM_KEYPOINTS,
    BenchmarkSample,
    MetricResult,
    metric_result_to_dict,
)
from src.contracts import SKELETON_EDGES
from src.cuda_memory import cap_cuda_memory, is_cuda_oom, release_cuda
from src.export_onnx import load_checkpoint
from src.inference.infer_server import preprocess_crop

if TYPE_CHECKING:  # pragma: no cover - typing only, no runtime import
    from src.models.base import BaseEstimator, ModelConfig

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers per python-coding-standards.md)                              #
# --------------------------------------------------------------------------------------------- #
XY_DIM: int = 2  # only the (x, y) coords are scored against the 2D benchmark ground truth
BATCH_AXIS: int = 0  # leading batch axis for the model input/output tensors
SINGLE_BATCH: int = 1  # one crop / one clip at a time
LAST_TIMESTEP: int = -1  # temporal models emit the last timestep of the clip
WARMUP_ITERATIONS: int = 3  # discarded forward passes that prime kernels before timing
P95_PERCENTILE: float = 95.0  # latency percentile reported alongside the median
MS_PER_SECOND: float = 1000.0  # milliseconds <-> seconds / FPS conversion

NUM_OVERLAY_SAMPLES: int = 6  # crops drawn in the prediction-overlay montage
OVERLAY_COLS: int = 3  # montage grid width (rows derived from sample count)
KEYPOINT_RADIUS_PX: int = 2  # drawn keypoint dot radius
SKELETON_THICKNESS_PX: int = 1  # drawn skeleton edge thickness
GT_COLOR_BGR: tuple[int, int, int] = (0, 255, 0)  # ground truth = green
PRED_COLOR_BGR: tuple[int, int, int] = (0, 0, 255)  # prediction = red
SKELETON_COLOR_BGR: tuple[int, int, int] = (200, 200, 200)  # skeleton bones = light grey

DEFAULT_LIMIT: int = 500  # default cap on evaluated samples
DEFAULT_DEVICE: str = "cpu"  # safe default; override with --device cuda
VALIDATION_DIR: str = "validation"  # output root for the PNG + JSON artifacts

# Adapter resolution: ``--dataset`` -> ``(module, class)``. Each adapter module exposes an iterable
# benchmark class constructed as ``Class(data_root)`` yielding ``BenchmarkSample``; imported lazily.
ADAPTER_MODULES: dict[str, str] = {
    "freihand": "src.benchmark.freihand_dataset",
    "ultralytics": "src.benchmark.ultralytics_dataset",
}
ADAPTER_CLASSES: dict[str, str] = {
    "freihand": "FreiHandBenchmark",
    "ultralytics": "UltralyticsHandBenchmark",
}
ADAPTER_DATASET_NAMES: dict[str, str] = {
    "freihand": "freihand",
    "ultralytics": "ultralytics_hand",
}
ADAPTER_DEFAULT_ROOTS: dict[str, str] = {
    "freihand": "data/external/freihand",
    "ultralytics": "data/external/ultralytics_handkeypoints",
}

MODEL_NAMES: tuple[str, ...] = ("cnn", "gru", "transformer")
DATASET_NAMES: tuple[str, ...] = tuple(ADAPTER_MODULES)

# One overlay entry: the crop and its (gt, pred) keypoints, all crop-relative normalized [0, 1].
OverlayData = tuple[np.ndarray, np.ndarray, np.ndarray]


def _predict_keypoints_xy(
    model: BaseEstimator,
    config: ModelConfig,
    crop_chw: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Run one crop through the model and return its ``[21, 2]`` crop-relative (x, y) prediction.

    CNN path: ``[1, C, S, S] -> [1, 21, D]``. Temporal path: the crop is replicated ``seq_len``
    times into a clip ``[1, seq_len, C, S, S]`` (mirroring the live sliding-window worker) and only
    the LAST timestep ``[1, 21, D]`` is kept. The first two coords (x, y) are returned for scoring.
    """
    crop_tensor = torch.from_numpy(crop_chw).to(device)
    with torch.inference_mode():
        if model.temporal:
            clip = crop_tensor.unsqueeze(BATCH_AXIS).unsqueeze(BATCH_AXIS)
            clip = clip.expand(SINGLE_BATCH, config.seq_len, *crop_tensor.shape)
            output = model(clip.contiguous())  # [1, seq_len, 21, D]
            keypoints = output[:, LAST_TIMESTEP]  # [1, 21, D]
        else:
            crop_batch = crop_tensor.unsqueeze(BATCH_AXIS)  # [1, C, S, S]
            keypoints = model(crop_batch)  # [1, 21, D]
    keypoints_xy = keypoints[0, :, :XY_DIM]  # [21, 2]
    return keypoints_xy.detach().cpu().numpy().astype(np.float32)


def run_benchmark(
    model: BaseEstimator,
    config: ModelConfig,
    samples: Iterable[BenchmarkSample],
    pck_thresholds: tuple[float, ...],
    device: str,
    max_samples: int,
) -> tuple[MetricResult, list[OverlayData]]:
    """Evaluate ``model`` over ``samples`` and return aggregate metrics plus overlay data.

    Pure compute — writes no files. ``model_name`` / ``dataset`` on the returned
    :class:`MetricResult` are left as empty placeholders for :func:`main` to fill before
    serialization. PCK is computed at every threshold in ``pck_thresholds`` and MPJPE over the
    visible (x, y) keypoints, both via the training metric functions (visibility-weighted).

    Args:
        model: a built :class:`BaseEstimator` in ``eval`` mode (CNN or temporal).
        config: the model's :class:`ModelConfig` (provides ``seq_len`` for the temporal clip).
        samples: any iterable of :class:`BenchmarkSample` (materialized and capped here).
        pck_thresholds: PCK acceptance radii as fractions of the crop side.
        device: torch device string (e.g. ``"cpu"`` / ``"cuda"``).
        max_samples: hard cap on the number of evaluated samples.

    Returns:
        ``(result, overlays)`` where ``overlays`` holds up to :data:`NUM_OVERLAY_SAMPLES`
        ``(crop_bgr, gt_xy, pred_xy)`` tuples for the montage.

    Raises:
        ValueError: if no samples are available to evaluate.
    """
    torch_device = torch.device(device)
    # Free any cached blocks left by a previously-evaluated model so a sequential 3-model sweep
    # starts each model from a clean allocator (does not accumulate VRAM across models).
    release_cuda(torch_device)
    model = model.to(torch_device)
    model.eval()

    # Materialize first: a one-shot generator would be exhausted by warmup, and the overlay reuse
    # needs random access to the first few crops.
    capped_samples = list(_take(samples, max_samples))
    if not capped_samples:
        raise ValueError("run_benchmark received no samples to evaluate")

    # Warmup so the timed pass measures steady-state kernels, not first-call compilation.
    warmup_crop = preprocess_crop(capped_samples[0].crop_bgr)
    for _ in range(WARMUP_ITERATIONS):
        _predict_keypoints_xy(model, config, warmup_crop, torch_device)

    pred_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    visibility_rows: list[np.ndarray] = []
    overlays: list[OverlayData] = []
    latencies_ms: list[float] = []

    # ``infer_device`` is the device the model currently lives on; it switches to CPU permanently
    # for the rest of the run after the first CUDA OOM so we never ping-pong (re-OOM) per sample.
    infer_device = torch_device
    for sample in capped_samples:
        crop_chw = preprocess_crop(sample.crop_bgr)
        start = time.perf_counter()
        try:
            pred_xy = _predict_keypoints_xy(model, config, crop_chw, infer_device)
        except Exception as exc:  # only CUDA OOM is recovered; everything else propagates
            if not is_cuda_oom(exc):
                raise
            logger.warning(
                "CUDA OOM on sample %s; releasing VRAM and falling back to CPU for the "
                "remaining samples",
                sample.image_path,
            )
            release_cuda(torch_device)
            infer_device = torch.device("cpu")
            model = model.to(infer_device)
            pred_xy = _predict_keypoints_xy(model, config, crop_chw, infer_device)
        latencies_ms.append((time.perf_counter() - start) * MS_PER_SECOND)

        pred_rows.append(pred_xy)
        target_rows.append(np.asarray(sample.gt_keypoints, dtype=np.float32))
        visibility_rows.append(np.asarray(sample.visibility, dtype=np.float32))
        if len(overlays) < NUM_OVERLAY_SAMPLES:
            overlays.append((sample.crop_bgr, sample.gt_keypoints, pred_xy))

    result = _aggregate_metrics(
        pred_rows, target_rows, visibility_rows, latencies_ms, pck_thresholds
    )
    # Move the model off the GPU and free its cached blocks BEFORE returning so the next model in a
    # sequential sweep loads into empty VRAM: release_cuda alone only frees the cache, not the
    # model's parameters, which keep occupying VRAM while the model references them on-device.
    if torch_device.type == "cuda":
        model.to("cpu")
    release_cuda(torch_device)
    return result, overlays


def _aggregate_metrics(
    pred_rows: list[np.ndarray],
    target_rows: list[np.ndarray],
    visibility_rows: list[np.ndarray],
    latencies_ms: list[float],
    pck_thresholds: tuple[float, ...],
) -> MetricResult:
    """Build a :class:`MetricResult` from accumulated per-sample arrays and latencies.

    All keypoints are 2D ``[N, 21, 2]`` so the imported metric functions score x, y only. PCK is
    visibility-weighted at each threshold; MPJPE is the visibility-weighted mean joint error.
    """
    from src.train import compute_mpjpe, compute_pck  # local import: keeps torch-heavy dep lazy

    pred = torch.from_numpy(np.stack(pred_rows)).float()  # [N, 21, 2]
    target = torch.from_numpy(np.stack(target_rows)).float()  # [N, 21, 2]
    visibility = torch.from_numpy(np.stack(visibility_rows)).float()  # [N, 21]

    pck: dict[float, float] = {
        threshold: float(compute_pck(pred, target, visibility, threshold))
        for threshold in pck_thresholds
    }
    mpjpe = float(compute_mpjpe(pred, target, visibility))

    latency_array = np.asarray(latencies_ms, dtype=np.float64)
    latency_median = float(np.median(latency_array))
    latency_p95 = float(np.percentile(latency_array, P95_PERCENTILE))
    fps = MS_PER_SECOND / latency_median if latency_median > 0.0 else 0.0

    return MetricResult(
        model_name="",
        dataset="",
        num_samples=len(pred_rows),
        pck=pck,
        mpjpe=mpjpe,
        latency_ms_median=latency_median,
        latency_ms_p95=latency_p95,
        fps=fps,
    )


def _take(samples: Iterable[BenchmarkSample], limit: int) -> Iterable[BenchmarkSample]:
    """Yield at most ``limit`` samples from ``samples`` (works on any iterable / generator)."""
    for index, sample in enumerate(samples):
        if index >= limit:
            return
        yield sample


# --------------------------------------------------------------------------------------------- #
# Overlay rendering (called only from main(); run_benchmark stays I/O-free)                      #
# --------------------------------------------------------------------------------------------- #
def _draw_keypoints(
    crop_bgr: np.ndarray,
    gt_xy: np.ndarray,
    pred_xy: np.ndarray,
) -> np.ndarray:
    """Draw GT (green) + PRED (red) keypoints and the skeleton onto a copy of ``crop_bgr``.

    ``gt_xy`` / ``pred_xy`` are ``[21, 2]`` crop-relative ``[0, 1]`` coords scaled to crop pixels.
    """
    canvas = np.ascontiguousarray(crop_bgr.copy(), dtype=np.uint8)
    height, width = canvas.shape[0], canvas.shape[1]
    gt_px = (gt_xy * np.array([width, height], dtype=np.float32)).astype(np.int32)
    pred_px = (pred_xy * np.array([width, height], dtype=np.float32)).astype(np.int32)

    for parent, child in SKELETON_EDGES:
        cv2.line(
            canvas,
            tuple(pred_px[parent]),
            tuple(pred_px[child]),
            SKELETON_COLOR_BGR,
            SKELETON_THICKNESS_PX,
        )
    for keypoint_index in range(NUM_KEYPOINTS):
        cv2.circle(canvas, tuple(gt_px[keypoint_index]), KEYPOINT_RADIUS_PX, GT_COLOR_BGR, -1)
        cv2.circle(canvas, tuple(pred_px[keypoint_index]), KEYPOINT_RADIUS_PX, PRED_COLOR_BGR, -1)
    return canvas


def _montage(panels: list[np.ndarray], cols: int) -> np.ndarray:
    """Tile equally-sized panels into a ``cols``-wide grid, padding the trailing row with black."""
    if not panels:
        raise ValueError("cannot build a montage from zero panels")
    rows = (len(panels) + cols - 1) // cols
    blank = np.zeros_like(panels[0])
    padded = panels + [blank] * (rows * cols - len(panels))
    row_images = [np.hstack(padded[row * cols : (row + 1) * cols]) for row in range(rows)]
    return np.vstack(row_images)


def _save_overlay_png(overlays: list[OverlayData], output_path: Path) -> None:
    """Render the prediction-overlay montage from ``overlays`` and write it to ``output_path``."""
    panels = [_draw_keypoints(crop, gt_xy, pred_xy) for crop, gt_xy, pred_xy in overlays]
    montage = _montage(panels, OVERLAY_COLS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), montage)
    logger.info("wrote prediction overlay: %s", output_path)


# --------------------------------------------------------------------------------------------- #
# Dataset adapter resolution (lazy — never imported at module top level)                         #
# --------------------------------------------------------------------------------------------- #
def _resolve_dataset(dataset: str, data_root: str) -> Iterable[BenchmarkSample]:
    """Lazily import the adapter for ``dataset`` and build its sample iterable from ``data_root``.

    Raises:
        ValueError: if ``dataset`` is unknown or the adapter class is missing.
        ImportError: if the adapter module cannot be imported.
    """
    if dataset not in ADAPTER_MODULES:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASET_NAMES}")
    module_name = ADAPTER_MODULES[dataset]
    class_name = ADAPTER_CLASSES[dataset]
    module = importlib.import_module(module_name)
    adapter_class = getattr(module, class_name, None)
    if adapter_class is None:
        raise ValueError(f"adapter {module_name} must expose class '{class_name}'")
    return adapter_class(data_root)


# --------------------------------------------------------------------------------------------- #
# CLI entry point                                                                               #
# --------------------------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the external-benchmark runner."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained hand-pose model on an external benchmark dataset."
    )
    parser.add_argument("--model", choices=MODEL_NAMES, required=True, help="model architecture")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="path to the trained .pt checkpoint"
    )
    parser.add_argument(
        "--dataset", choices=DATASET_NAMES, required=True, help="benchmark dataset to evaluate on"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="dataset root directory (default: per-dataset path under data/benchmark/)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"maximum number of samples to evaluate (default: {DEFAULT_LIMIT})",
    )
    parser.add_argument(
        "--device", type=str, default=DEFAULT_DEVICE, help="torch device, e.g. cpu or cuda"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load a checkpoint, run the benchmark, and write the overlay PNG + metrics JSON.

    Returns a process exit code (``0`` on success).
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args(argv)

    default_root = ADAPTER_DEFAULT_ROOTS[args.dataset]
    data_root = args.data_root if args.data_root is not None else default_root
    samples = _resolve_dataset(args.dataset, data_root)

    # Resolve the device, falling back to CPU when CUDA was requested but is unavailable, then hard-
    # cap the process to the currently-free VRAM so this benchmark can never exhaust the GPU.
    torch_device = torch.device(args.device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        logger.warning("--device cuda requested but CUDA is unavailable; falling back to cpu")
        torch_device = torch.device("cpu")
    cap_cuda_memory(torch_device)

    model, config = load_checkpoint(args.model, args.checkpoint)

    result, overlays = run_benchmark(
        model=model,
        config=config,
        samples=samples,
        pck_thresholds=DEFAULT_PCK_THRESHOLDS,
        device=str(torch_device),
        max_samples=args.limit,
    )

    # run_benchmark leaves these blank by contract; the CLI owns provenance.
    result["model_name"] = args.model
    result["dataset"] = ADAPTER_DATASET_NAMES[args.dataset]

    validation_dir = Path(VALIDATION_DIR)
    png_path = validation_dir / f"pred_{args.model}_{args.dataset}.png"
    json_path = validation_dir / f"bench_{args.model}_{args.dataset}.json"

    if overlays:
        _save_overlay_png(overlays, png_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(metric_result_to_dict(result), indent=2), encoding="utf-8")

    pck_summary = ", ".join(f"PCK@{t}={v:.3f}" for t, v in result["pck"].items())
    logger.info(
        "%s on %s | n=%d | %s | MPJPE=%.4f | median=%.2fms p95=%.2fms | %.1f FPS -> %s",
        args.model,
        result["dataset"],
        result["num_samples"],
        pck_summary,
        result["mpjpe"],
        result["latency_ms_median"],
        result["latency_ms_p95"],
        result["fps"],
        json_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
