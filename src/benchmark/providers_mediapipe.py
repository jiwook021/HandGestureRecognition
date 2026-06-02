"""MediaPipe-direct hand-pose provider for the bake-off.

This wraps Google's MediaPipe Tasks ``HandLandmarker`` as a :class:`~src.benchmark.pose_provider.
PoseProvider` so the SAME :func:`~src.benchmark.pose_provider.bench_provider` entry scores it on the
EXACT eval samples (PCK / MPJPE / latency) the trained estimators run through. Unlike
:mod:`src.localize.hand_localizer`, where MediaPipe is only the *cropper*, here MediaPipe is the
full pose source: it both detects the hand and emits the 21 landmarks that become the prediction.

Coordinate frame. The landmarker runs on ``sample.crop_bgr`` (the ``CROP_SIZE x CROP_SIZE`` hand
crop). MediaPipe normalizes its landmark ``x, y`` to the INPUT image — which here *is* the crop — so
the returned ``(x, y)`` are already crop-relative ``[0, 1]``, the same frame as
``sample.gt_keypoints``; no divide by ``CROP_SIZE`` is needed. MediaPipe's 21-joint order is the
canonical order this repo pins in :data:`src.contracts.KEYPOINT_NAMES`, so the remap is the identity
permutation (:func:`~src.benchmark.contracts.remap_to_canonical` with
:data:`CANON_FROM_MEDIAPIPE`) — asserted in the tests, never inverted here.

Miss policy. MediaPipe's palm detector can reject a tight crop where the hand fills the frame with
no margin (measured ~73% detection on the FreiHAND eval crops). When NO hand is detected,
:meth:`MediaPipePoseProvider.predict` deliberately returns the crop centre repeated for all 21
joints (``[0.5, 0.5]``) — a clear, *stateless* miss that scores as a centre cluster. It does NOT
fall back to the previous result: ``bench_provider`` warms up by calling ``predict`` on the first
sample repeatedly, so any cross-call state would be seeded incoherently; a benchmark provider must
stay stateless. Use :func:`measure_detection_rate` to report detector recall separately from PCK.

This module lazily imports ``mediapipe`` and ``cv2`` only inside the methods that need them, so it
imports cleanly (and the class API stays testable) in an environment without the deep-learning /
mediapipe stack.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

from src.benchmark.contracts import (
    COORD_DIM_2D,
    BenchmarkSample,
    remap_to_canonical,
)
from src.contracts import NUM_KEYPOINTS
from src.localize.hand_localizer import (
    DEFAULT_LANDMARKER_MODEL_PATH,
    build_image_landmarker,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, no runtime import
    import numpy.typing as npt

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers per python-coding-standards.md)                              #
# --------------------------------------------------------------------------------------------- #
COORD_DIM_3D: int = 3  # predict_xyz emits (x, y, z) with MediaPipe relative depth
PROVIDER_NAME: str = "mediapipe"  # surfaced as model_name in the metrics JSON
CROP_CENTER: float = 0.5  # crop-relative centre coordinate used for a no-detection miss
NORM_MIN: float = 0.0  # crop-relative coordinate clamp lower bound
NORM_MAX: float = 1.0  # crop-relative coordinate clamp upper bound

# MediaPipe Hands' 21-joint order IS this repo's canonical KEYPOINT_NAMES order (wrist; thumb
# CMC->MCP->IP->TIP; index..pinky MCP->PIP->DIP->TIP), so the canonical remap is the identity. Kept
# as a named permutation (the single place to fix should MediaPipe's order ever diverge) — verified
# in tests/test_providers_mediapipe.py.
CANON_FROM_MEDIAPIPE: tuple[int, ...] = tuple(range(NUM_KEYPOINTS))


class MediaPipePoseProvider:
    """Adapt MediaPipe's ``HandLandmarker`` to the :class:`PoseProvider` bake-off contract.

    Builds the landmarker lazily on first use so importing this module (and constructing the
    provider) never requires mediapipe or the ``.task`` asset until a prediction is actually run.

    Args:
        model_path: path to the downloaded MediaPipe HandLandmarker ``.task`` model asset.
    """

    def __init__(self, model_path: str = DEFAULT_LANDMARKER_MODEL_PATH) -> None:
        self._model_path = model_path
        self._landmarker: object | None = None
        self.name = PROVIDER_NAME

    def _ensure_landmarker(self) -> object:
        """Build the IMAGE-mode ``HandLandmarker`` on first use (lazy mediapipe import)."""
        if self._landmarker is None:
            self._landmarker = build_image_landmarker(self._model_path)
        return self._landmarker

    def detect_landmarks(self, sample: BenchmarkSample) -> npt.NDArray[np.float32] | None:
        """Run MediaPipe on the crop and return the first hand's ``[21, 3]`` (x, y, z), or ``None``.

        The returned ``x, y`` are crop-relative ``[0, 1]`` (MediaPipe normalizes to the input image,
        which is the crop); ``z`` is MediaPipe's relative depth. Returns ``None`` when the palm
        detector finds no hand on this crop.
        """
        import cv2
        import mediapipe as mp

        landmarker = self._ensure_landmarker()
        rgb = cv2.cvtColor(sample.crop_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        detection = landmarker.detect(mp_image)  # type: ignore[attr-defined]

        hand_landmarks = getattr(detection, "hand_landmarks", None)
        if not hand_landmarks:
            return None
        first_hand = hand_landmarks[0]  # take the first detected hand (the eval crop is one hand)
        native = np.asarray(
            [(lm.x, lm.y, lm.z) for lm in first_hand], dtype=np.float32
        )
        return remap_to_canonical(native, CANON_FROM_MEDIAPIPE).astype(np.float32)

    def predict(self, sample: BenchmarkSample) -> npt.NDArray[np.float32]:
        """Return ``[NUM_KEYPOINTS, 2]`` crop-relative ``[0, 1]`` keypoints (centre on a miss)."""
        landmarks = self.detect_landmarks(sample)
        if landmarks is None:
            return np.full((NUM_KEYPOINTS, COORD_DIM_2D), CROP_CENTER, dtype=np.float32)
        return np.clip(landmarks[:, :COORD_DIM_2D], NORM_MIN, NORM_MAX).astype(np.float32)

    def predict_xyz(self, sample: BenchmarkSample) -> npt.NDArray[np.float32] | None:
        """Return ``[NUM_KEYPOINTS, 3]`` (x, y crop-relative + MediaPipe relative ``z``), or center.

        Depth is MediaPipe's per-frame relative ``z`` from ``hand_landmarks`` (NOT the metric
        ``hand_world_landmarks``), available for the 3D pinch / bake-off depth comparison. On a
        no-detection miss this mirrors :meth:`predict`: centre ``x, y`` with ``z = 0``.
        """
        landmarks = self.detect_landmarks(sample)
        if landmarks is None:
            miss = np.full((NUM_KEYPOINTS, COORD_DIM_3D), CROP_CENTER, dtype=np.float32)
            miss[:, COORD_DIM_2D] = NORM_MIN  # z has no meaningful centre -> 0
            return miss
        xy = np.clip(landmarks[:, :COORD_DIM_2D], NORM_MIN, NORM_MAX)
        out = np.empty((NUM_KEYPOINTS, COORD_DIM_3D), dtype=np.float32)
        out[:, :COORD_DIM_2D] = xy
        out[:, COORD_DIM_2D] = landmarks[:, COORD_DIM_2D]  # MediaPipe relative depth, unclamped
        return out


def measure_detection_rate(
    provider: MediaPipePoseProvider,
    samples: Iterable[BenchmarkSample],
) -> tuple[int, int]:
    """Count how many samples MediaPipe found a hand on (detector recall), warmup-free.

    Computed in its OWN pass over the materialized samples — separate from
    :func:`~src.benchmark.pose_provider.bench_provider`, whose warmup repeatedly predicts the first
    sample and would otherwise contaminate the rate. Each sample is probed exactly once.

    Args:
        provider: the MediaPipe provider whose landmarker recall is measured.
        samples: the SAME materialized samples passed to ``bench_provider``.

    Returns:
        ``(num_detected, num_total)`` — divide for the detection-rate fraction.
    """
    total = 0
    detected = 0
    for sample in samples:
        total += 1
        if provider.detect_landmarks(sample) is not None:
            detected += 1
    logger.info("MediaPipe detection rate: %d/%d", detected, total)
    return detected, total
