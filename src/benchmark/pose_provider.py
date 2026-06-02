"""Provider abstraction for the hand-pose benchmark bake-off.

This module generalizes the external benchmark from "a single trained HOT3D estimator" to "any
object that maps a :class:`~src.benchmark.contracts.BenchmarkSample` to ``[21, 2]`` crop-relative
keypoints". Each candidate in the bake-off (the current CNN, a MediaPipe baseline, an external
ONNX model, a learned refiner, ...) only has to satisfy the small :class:`PoseProvider` Protocol;
:func:`bench_provider` is the single entry every candidate runs through, so all candidates are
scored on the EXACT same samples with the EXACT same PCK / MPJPE / latency math.

The metric math is NOT reimplemented here: :func:`bench_provider` accumulates the same per-sample
arrays :func:`src.benchmark.external_eval.run_benchmark` does and defers to
:func:`src.benchmark.external_eval._aggregate_metrics`, so a provider that wraps the trained CNN
produces byte-identical metrics to the original ``run_benchmark`` path.

This module imports torch (via the optional :class:`TorchModelProvider`), but the Protocol itself
is torch-free, so a numpy-only provider never pays for the deep-learning stack.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
import torch

from src.benchmark.contracts import (
    COORD_DIM_2D,
    BenchmarkSample,
    MetricResult,
    metric_result_to_dict,
)
from src.benchmark.external_eval import (
    NUM_OVERLAY_SAMPLES,
    WARMUP_ITERATIONS,
    OverlayData,
    _aggregate_metrics,
    _predict_keypoints_xy,
    _save_overlay_png,
    _take,
)
from src.contracts import NUM_KEYPOINTS
from src.inference.infer_server import preprocess_crop

if TYPE_CHECKING:  # pragma: no cover - typing only, no runtime import
    from src.models.base import BaseEstimator, ModelConfig

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers per python-coding-standards.md)                              #
# --------------------------------------------------------------------------------------------- #
MS_PER_SECOND: float = 1000.0  # milliseconds <-> seconds conversion
DEFAULT_DEVICE: str = "cpu"  # safe default for TorchModelProvider
KEYPOINTS_SHAPE: tuple[int, int] = (NUM_KEYPOINTS, COORD_DIM_2D)  # contract predict() return shape


# --------------------------------------------------------------------------------------------- #
# Provider protocol                                                                              #
# --------------------------------------------------------------------------------------------- #
@runtime_checkable
class PoseProvider(Protocol):
    """A hand-pose source the bake-off can benchmark.

    A provider receives the full :class:`BenchmarkSample` (so it may use ``crop_bgr`` directly, or
    re-read the original image from ``image_path``) and returns its keypoint estimate in the SAME
    coordinate frame as ``sample.gt_keypoints``: crop-relative, normalized ``[0, 1]``.

    The REQUIRED surface — checked structurally by :func:`isinstance` — is just ``name`` +
    :meth:`predict`, so the smallest possible provider is any object with those two members. A
    provider with metric depth MAY additionally implement
    ``predict_xyz(sample) -> np.ndarray | None`` (``[NUM_KEYPOINTS, 3]``); callers probe for it via
    :func:`provider_predict_xyz`, which returns ``None`` for providers that omit it. ``predict_xyz``
    is deliberately NOT part of this Protocol so depth-less providers stay structurally valid.

    Attributes:
        name: human-readable provider name, used as ``model_name`` in the emitted metrics.
    """

    name: str

    def predict(self, sample: BenchmarkSample) -> np.ndarray:
        """Return ``[NUM_KEYPOINTS, 2]`` float32 keypoints in crop-relative ``[0, 1]``."""
        ...


def provider_predict_xyz(provider: PoseProvider, sample: BenchmarkSample) -> np.ndarray | None:
    """Return a provider's optional 3D estimate, or ``None`` if it has no ``predict_xyz``.

    The default for any provider that does not implement metric depth is ``None`` — this helper
    centralizes that fallback so callers never have to ``hasattr``-guard themselves.
    """
    predict_xyz = getattr(provider, "predict_xyz", None)
    if predict_xyz is None:
        return None
    result = predict_xyz(sample)
    return None if result is None else np.asarray(result, dtype=np.float32)


# --------------------------------------------------------------------------------------------- #
# Torch-model provider (wraps the existing trained estimators)                                   #
# --------------------------------------------------------------------------------------------- #
class TorchModelProvider:
    """Adapt a trained :class:`BaseEstimator` (+ its :class:`ModelConfig`) to :class:`PoseProvider`.

    Routes every prediction through the SAME preprocessing
    (:func:`src.inference.infer_server.preprocess_crop`) and forward path
    (:func:`src.benchmark.external_eval._predict_keypoints_xy`) the original
    :func:`run_benchmark` uses, so the trained CNN / GRU / Transformer benchmark identically
    whether driven by ``run_benchmark`` or by :func:`bench_provider`.

    Args:
        model: a built estimator (moved to ``device`` and put in ``eval`` mode here).
        config: the model's config (provides ``seq_len`` for the temporal clip path).
        name: provider name surfaced in the metrics JSON.
        device: torch device string (e.g. ``"cpu"`` / ``"cuda"``).
    """

    def __init__(
        self,
        model: BaseEstimator,
        config: ModelConfig,
        name: str,
        device: str = DEFAULT_DEVICE,
    ) -> None:
        self._device = torch.device(device)
        self._model = model.to(self._device)
        self._model.eval()
        self._config = config
        self.name = name

    def predict(self, sample: BenchmarkSample) -> np.ndarray:
        """Return the model's ``[NUM_KEYPOINTS, 2]`` crop-relative ``[0, 1]`` keypoints."""
        crop_chw = preprocess_crop(sample.crop_bgr)
        return _predict_keypoints_xy(self._model, self._config, crop_chw, self._device)

    def predict_xyz(self, sample: BenchmarkSample) -> np.ndarray | None:
        """No metric depth from the 2D estimators — always ``None``."""
        return None


# --------------------------------------------------------------------------------------------- #
# Single bake-off entry point                                                                    #
# --------------------------------------------------------------------------------------------- #
def bench_provider(
    provider: PoseProvider,
    samples: Iterable[BenchmarkSample],
    pck_thresholds: tuple[float, ...],
    max_samples: int,
    out_json: str,
    out_overlay: str | None = None,
    dataset: str = "",
) -> dict[str, object]:
    """Benchmark one :class:`PoseProvider` over ``samples`` and write its metrics + overlay.

    This is the single function every bake-off candidate calls. It mirrors
    :func:`run_benchmark` exactly: materialize and cap the samples, warm the provider up, time each
    :meth:`PoseProvider.predict` call, accumulate per-sample preds / targets / visibility, and
    delegate to :func:`src.benchmark.external_eval._aggregate_metrics` for PCK@thresholds + MPJPE +
    latency/FPS. CUDA-OOM recovery is intentionally NOT handled here — that is the provider's own
    concern (a :class:`TorchModelProvider` may catch it internally if desired).

    Args:
        provider: any object satisfying :class:`PoseProvider`.
        samples: any iterable of :class:`BenchmarkSample` (materialized and capped here).
        pck_thresholds: PCK acceptance radii as fractions of the crop side.
        max_samples: hard cap on the number of evaluated samples.
        out_json: path to write the :func:`metric_result_to_dict` JSON to.
        out_overlay: optional path for the GT(green)/pred(red) overlay PNG; ``None`` skips it.
        dataset: dataset name recorded on the metrics (e.g. ``"freihand_eval"``); default ``""``.

    Returns:
        The JSON-serialisable metrics dict (also written to ``out_json``).

    Raises:
        ValueError: if no samples are available to evaluate.
    """
    capped_samples = list(_take(samples, max_samples))
    if not capped_samples:
        raise ValueError("bench_provider received no samples to evaluate")

    # Warm up so the timed loop measures steady-state (kernel priming / lazy init done once).
    for _ in range(WARMUP_ITERATIONS):
        provider.predict(capped_samples[0])

    pred_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    visibility_rows: list[np.ndarray] = []
    overlays: list[OverlayData] = []
    latencies_ms: list[float] = []

    for sample in capped_samples:
        start = time.perf_counter()
        pred_xy = provider.predict(sample)
        latencies_ms.append((time.perf_counter() - start) * MS_PER_SECOND)

        pred_xy = _validate_prediction(pred_xy, provider.name)
        pred_rows.append(pred_xy)
        target_rows.append(np.asarray(sample.gt_keypoints, dtype=np.float32))
        visibility_rows.append(np.asarray(sample.visibility, dtype=np.float32))
        if len(overlays) < NUM_OVERLAY_SAMPLES:
            overlays.append((sample.crop_bgr, sample.gt_keypoints, pred_xy))

    result: MetricResult = _aggregate_metrics(
        pred_rows, target_rows, visibility_rows, latencies_ms, pck_thresholds
    )
    result["model_name"] = provider.name
    result["dataset"] = dataset

    metrics = metric_result_to_dict(result)
    json_path = Path(out_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if out_overlay is not None and overlays:
        _save_overlay_png(overlays, Path(out_overlay))

    logger.info(
        "provider '%s' on %s | n=%d | %s | MPJPE=%.4f | %.1f FPS -> %s",
        provider.name,
        dataset or "(unnamed)",
        result["num_samples"],
        ", ".join(f"PCK@{t}={v:.3f}" for t, v in result["pck"].items()),
        result["mpjpe"],
        result["fps"],
        json_path,
    )
    return metrics


def _validate_prediction(pred_xy: np.ndarray, provider_name: str) -> np.ndarray:
    """Coerce a provider prediction to ``[NUM_KEYPOINTS, 2]`` float32 and validate its shape.

    Raises:
        ValueError: if the provider returned the wrong keypoint shape.
    """
    pred_array = np.asarray(pred_xy, dtype=np.float32)
    if pred_array.shape != KEYPOINTS_SHAPE:
        raise ValueError(
            f"provider '{provider_name}' must return {KEYPOINTS_SHAPE} keypoints; "
            f"got {pred_array.shape!r}"
        )
    return pred_array
