"""Shared import-root for the external human-hand benchmark harness.

This module is the single contract every benchmark adapter (FreiHAND, Ultralytics hand-keypoints,
etc.) imports from. The harness evaluates the HOT3D pose models against public human-hand datasets
by feeding each model crops produced with **exactly the same crop convention used during training**
— that convention lives in :func:`src.contracts.square_and_pad` and is reused verbatim here so the
benchmark input distribution matches the trained input distribution. Reusing the training crop is
the whole point: a benchmark that crops differently measures crop mismatch, not model quality.

Per-adapter flow:

1. The adapter loads a full image plus 21 pixel keypoints in that dataset's native joint order.
2. It remaps those keypoints into the canonical MediaPipe order via :func:`remap_to_canonical`
   using the dataset's ``CANON_FROM_*`` permutation.
3. It calls :func:`crop_and_normalize_gt`, which builds a tight bbox from the visible keypoints,
   squares + pads it with :func:`square_and_pad`, crops, resizes to ``CROP_SIZE``, and emits a
   :class:`BenchmarkSample` whose ground-truth keypoints are crop-relative normalized to ``[0, 1]``
   — the same coordinate space the model's keypoint head regresses in.
4. The harness runs the model, compares predictions to ``BenchmarkSample.gt_keypoints``, and
   accumulates a :class:`MetricResult` (PCK / MPJPE / latency / FPS) serialised via
   :func:`metric_result_to_dict`.

This module is numpy + cv2 only and MUST NOT import torch, so adapters stay light and importable in
environments without the deep-learning stack. The canonical 21-keypoint layout, crop size, and
:func:`square_and_pad` are imported from :mod:`src.contracts` and never redefined here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

import cv2
import numpy as np

from src.contracts import CROP_SIZE, NUM_KEYPOINTS, square_and_pad

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers per python-coding-standards.md)                              #
# --------------------------------------------------------------------------------------------- #
COORD_DIM_2D: int = 2  # benchmark ground truth is 2D (x, y) only
NUM_IMAGE_CHANNELS: int = 3  # BGR
IMAGE_NDIM: int = 3  # [H, W, C]
NORM_MIN: float = 0.0  # lower bound of crop-relative normalized coordinates
NORM_MAX: float = 1.0  # upper bound of crop-relative normalized coordinates
VISIBLE_FLAG: float = 1.0  # visibility value for an in-crop keypoint
INVISIBLE_FLAG: float = 0.0  # visibility value for an out-of-crop / occluded keypoint
DEFAULT_PCK_THRESHOLDS: tuple[float, ...] = (0.05, 0.10, 0.20)  # PCK@ fractions of crop side


# --------------------------------------------------------------------------------------------- #
# Benchmark sample contract                                                                      #
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class BenchmarkSample:
    """One evaluation example: a model-ready crop plus crop-relative ground-truth keypoints.

    ``eq=False`` because the frozen dataclass's auto-generated ``__eq__`` / ``__hash__`` cannot
    handle numpy arrays (ambiguous truth value / unhashable); frozenness is still enforced.

    Attributes:
        crop_bgr: ``[CROP_SIZE, CROP_SIZE, 3]`` uint8 BGR image — the exact convention the model's
            ``preprocess_crop`` expects (same as the live localizer feeds the pose worker).
        gt_keypoints: ``[NUM_KEYPOINTS, 2]`` float32, crop-relative normalized to ``[0, 1]``
            (``x`` and ``y`` each over the crop box, so they are resize-independent).
        visibility: ``[NUM_KEYPOINTS]`` float32 in ``{0, 1}`` (or ``[0, 1]``). Keypoints that fall
            outside the crop box are forced to ``0``.
        image_path: provenance — the source image this sample was cropped from.
    """

    crop_bgr: np.ndarray
    gt_keypoints: np.ndarray
    visibility: np.ndarray
    image_path: str


def _square_and_pad_with_ratio(
    bbox_xyxy: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    pad_ratio: float,
) -> tuple[int, int, int, int]:
    """Crop-box mirror of :func:`square_and_pad` with a caller-supplied pad ratio.

    :func:`src.contracts.square_and_pad` hardcodes ``CROP_PAD_RATIO`` and exposes no ratio
    argument, so this private helper reproduces its math for the rare benchmark case that needs a
    different padding. It MUST stay byte-for-byte consistent with ``square_and_pad`` if that
    function ever changes; the default (``pad_ratio is None``) path always calls the real function.
    """
    x_min, y_min, x_max, y_max = bbox_xyxy
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0
    box_width = x_max - x_min
    box_height = y_max - y_min

    longer_side = float(max(box_width, box_height))
    half_side = longer_side * (1.0 + 2.0 * pad_ratio) / 2.0

    left = center_x - half_side
    top = center_y - half_side
    right = center_x + half_side
    bottom = center_y + half_side

    clamped_left = round(max(0.0, left))
    clamped_top = round(max(0.0, top))
    clamped_right = round(min(float(image_width), right))
    clamped_bottom = round(min(float(image_height), bottom))
    return clamped_left, clamped_top, clamped_right, clamped_bottom


def _tight_bbox_from_visible(
    keypoints_uv: np.ndarray,
    visibility: np.ndarray,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Return a tight ``(x_min, y_min, x_max, y_max)`` bbox over the visible keypoints.

    Falls back to the full image extent if no keypoint is marked visible, so the crop stays valid.
    """
    visible_mask = visibility > INVISIBLE_FLAG
    if not bool(np.any(visible_mask)):
        return 0.0, 0.0, float(image_width), float(image_height)

    visible_uv = keypoints_uv[visible_mask]
    x_min = float(visible_uv[:, 0].min())
    y_min = float(visible_uv[:, 1].min())
    x_max = float(visible_uv[:, 0].max())
    y_max = float(visible_uv[:, 1].max())
    return x_min, y_min, x_max, y_max


def crop_and_normalize_gt(
    image_bgr: np.ndarray,
    keypoints_uv: np.ndarray,
    visibility: np.ndarray | None = None,
    pad_ratio: float | None = None,
    image_path: str = "",
) -> BenchmarkSample:
    """Crop a hand from a full image and emit a model-ready, crop-relative benchmark sample.

    The crop box is produced by :func:`square_and_pad` (training convention) from a tight bbox over
    the visible keypoints, so the model sees the same input distribution it trained on. Ground-truth
    keypoints are translated to the crop origin and normalized per-axis by the crop box's own pixel
    width/height — this is exact and resize-independent even when ``square_and_pad`` clamps the box
    against an image border (making it non-square in pixels before the resize to ``CROP_SIZE``).

    Args:
        image_bgr: full source image ``[H, W, 3]`` uint8 BGR.
        keypoints_uv: ``[NUM_KEYPOINTS, 2]`` pixel ``(u, v)`` coords in the FULL image, already in
            canonical MediaPipe order (use :func:`remap_to_canonical` first if needed).
        visibility: optional ``[NUM_KEYPOINTS]`` flags; ``None`` treats every keypoint as visible.
        pad_ratio: optional padding override. ``None`` (default) uses the training-shared
            :func:`square_and_pad`; a float routes through the in-sync mirror helper.
        image_path: provenance string stored verbatim on the returned sample (default ``""``).

    Returns:
        A :class:`BenchmarkSample` with a ``CROP_SIZE x CROP_SIZE`` crop and ``[0, 1]`` keypoints.

    Raises:
        ValueError: on a malformed image or wrong keypoint shape.
    """
    if image_bgr.ndim != IMAGE_NDIM or image_bgr.shape[2] != NUM_IMAGE_CHANNELS:
        raise ValueError(f"image_bgr must be [H, W, 3], got shape {image_bgr.shape!r}")
    keypoints_uv = np.asarray(keypoints_uv, dtype=np.float32)
    if keypoints_uv.shape != (NUM_KEYPOINTS, COORD_DIM_2D):
        raise ValueError(
            f"keypoints_uv must be [{NUM_KEYPOINTS}, {COORD_DIM_2D}], got {keypoints_uv.shape!r}"
        )

    image_height, image_width = int(image_bgr.shape[0]), int(image_bgr.shape[1])

    if visibility is None:
        visibility = np.full(NUM_KEYPOINTS, VISIBLE_FLAG, dtype=np.float32)
    else:
        visibility = np.asarray(visibility, dtype=np.float32).reshape(NUM_KEYPOINTS)

    bbox = _tight_bbox_from_visible(keypoints_uv, visibility, image_width, image_height)
    if pad_ratio is None:
        left, top, right, bottom = square_and_pad(bbox, image_width, image_height)
    else:
        left, top, right, bottom = _square_and_pad_with_ratio(
            bbox, image_width, image_height, pad_ratio
        )

    box_width = max(right - left, 1)  # guard against a degenerate (zero-width) clamped box
    box_height = max(bottom - top, 1)

    crop_raw = image_bgr[top:bottom, left:right]
    crop_bgr = cv2.resize(crop_raw, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
    crop_bgr = np.ascontiguousarray(crop_bgr, dtype=np.uint8)

    gt_keypoints = np.empty((NUM_KEYPOINTS, COORD_DIM_2D), dtype=np.float32)
    gt_keypoints[:, 0] = (keypoints_uv[:, 0] - left) / float(box_width)
    gt_keypoints[:, 1] = (keypoints_uv[:, 1] - top) / float(box_height)

    # A keypoint outside the (un-clamped) [0, 1] box is not in the crop -> mark invisible, then
    # clamp coordinates so the returned range invariant always holds.
    inside_mask = (
        (gt_keypoints[:, 0] >= NORM_MIN)
        & (gt_keypoints[:, 0] <= NORM_MAX)
        & (gt_keypoints[:, 1] >= NORM_MIN)
        & (gt_keypoints[:, 1] <= NORM_MAX)
    )
    out_visibility = np.where(inside_mask, visibility, INVISIBLE_FLAG).astype(np.float32)
    gt_keypoints = np.clip(gt_keypoints, NORM_MIN, NORM_MAX).astype(np.float32)

    return BenchmarkSample(
        crop_bgr=crop_bgr,
        gt_keypoints=gt_keypoints,
        visibility=out_visibility,
        image_path=image_path,
    )


# --------------------------------------------------------------------------------------------- #
# Metric result contract                                                                         #
# --------------------------------------------------------------------------------------------- #
class MetricResult(TypedDict):
    """Aggregate benchmark scores for one model on one dataset.

    Attributes:
        model_name: registry name of the evaluated estimator.
        dataset: benchmark dataset name (e.g. ``"freihand"``, ``"ultralytics_hand"``).
        num_samples: number of evaluated samples.
        pck: mapping ``threshold -> PCK value``; threshold is a fraction of the crop side, value in
            ``[0, 1]``. See :data:`DEFAULT_PCK_THRESHOLDS`.
        mpjpe: mean per-joint position error over visible keypoints, in normalized crop units.
        latency_ms_median: median single-sample inference latency in milliseconds.
        latency_ms_p95: 95th-percentile single-sample inference latency in milliseconds.
        fps: throughput in frames per second.
    """

    model_name: str
    dataset: str
    num_samples: int
    pck: dict[float, float]
    mpjpe: float
    latency_ms_median: float
    latency_ms_p95: float
    fps: float


def metric_result_to_dict(result: MetricResult) -> dict[str, object]:
    """Return a JSON-serialisable plain dict for a :class:`MetricResult`.

    ``json`` cannot serialise float dict keys, so ``pck`` is re-keyed as strings; everything else is
    copied through as native Python scalars.
    """
    return {
        "model_name": str(result["model_name"]),
        "dataset": str(result["dataset"]),
        "num_samples": int(result["num_samples"]),
        "pck": {str(threshold): float(value) for threshold, value in result["pck"].items()},
        "mpjpe": float(result["mpjpe"]),
        "latency_ms_median": float(result["latency_ms_median"]),
        "latency_ms_p95": float(result["latency_ms_p95"]),
        "fps": float(result["fps"]),
    }


# --------------------------------------------------------------------------------------------- #
# Keypoint-order remaps into the canonical MediaPipe layout                                      #
# --------------------------------------------------------------------------------------------- #
# Both FreiHAND and the Ultralytics hand-keypoints dataset document the standard MediaPipe /
# OpenPose 21-joint order: wrist; thumb CMC -> MCP -> IP -> TIP; index MCP -> PIP -> DIP -> TIP;
# ... pinky. That is byte-identical to KEYPOINT_NAMES, so BOTH remaps are almost certainly the
# IDENTITY permutation (0..20). This is an ASSUMPTION to verify empirically: each adapter renders
# an overlay PNG of gt_keypoints on its crop, and if a finger/joint lands wrong, THIS tuple is the
# single place to fix (re-order the indices for that dataset) — no adapter code changes.
CANON_FROM_FREIHAND: tuple[int, ...] = tuple(range(NUM_KEYPOINTS))
CANON_FROM_ULTRALYTICS: tuple[int, ...] = tuple(range(NUM_KEYPOINTS))


def remap_to_canonical(
    keypoints: np.ndarray,
    canon_from_source: tuple[int, ...],
) -> np.ndarray:
    """Reorder source-ordered keypoints into canonical MediaPipe order.

    Direction (do not invert): ``canonical[i] = source[canon_from_source[i]]``. So
    ``canon_from_source[i]`` is the index, in the dataset's native order, of the joint that belongs
    at canonical slot ``i`` (``KEYPOINT_NAMES[i]``).

    Args:
        keypoints: ``[NUM_KEYPOINTS, ...]`` array in the source dataset's joint order.
        canon_from_source: length-``NUM_KEYPOINTS`` permutation (e.g. :data:`CANON_FROM_FREIHAND`).

    Returns:
        A new array in canonical order, same trailing shape and dtype as ``keypoints``.

    Raises:
        ValueError: if the permutation length does not match ``NUM_KEYPOINTS`` or the keypoint count
            is wrong.
    """
    if len(canon_from_source) != NUM_KEYPOINTS:
        raise ValueError(
            f"canon_from_source must have {NUM_KEYPOINTS} indices, got {len(canon_from_source)}"
        )
    keypoints = np.asarray(keypoints)
    if keypoints.shape[0] != NUM_KEYPOINTS:
        raise ValueError(
            f"keypoints must have {NUM_KEYPOINTS} rows, got {keypoints.shape[0]}"
        )
    index = np.asarray(canon_from_source, dtype=np.intp)
    return keypoints[index]
