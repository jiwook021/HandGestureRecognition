"""Selectable LIVE hand-pose providers for the inference worker.

The bake-off (``src/benchmark``) scores several pose sources offline on FreiHAND eval crops; this
module exposes the SAME sources to the *live* worker behind one tiny uniform method so
``--pose-provider {cnn, mediapipe}`` can swap the pose engine without touching the rest of
``infer_server.py``. Each provider takes one raw ``CROP_SIZE x CROP_SIZE`` BGR crop and returns
crop-relative ``[0, 1]`` keypoints plus an optional per-joint depth:

    predict_crop(crop_bgr) -> (keypoints_xy [NUM_KEYPOINTS, 2], keypoints_z [NUM_KEYPOINTS] or None)

* :class:`CnnOnnxLiveProvider` — the existing ONNX-Runtime forward pass (the original behaviour),
  preserved verbatim so ``--pose-provider cnn`` is byte-for-byte the legacy path. Returns
  ``(keypoints, None)`` — the CNN estimator is 2D (or 3D, ``coord_dim`` aware, in which case it
  still has no MediaPipe-style relative ``z``, so ``None`` is returned for the depth hook).
* :class:`MediaPipeLiveProvider` — wraps the bake-off's ``MediaPipePoseProvider``, surfacing
  MediaPipe's relative depth via ``predict_xyz`` so the 3D pinch hook gets a ``z`` channel.

The benchmark providers consume a :class:`~src.benchmark.contracts.BenchmarkSample`, so the
MediaPipe wrapper builds a throwaway sample around the raw crop (dummy ground truth / visibility /
path) to reuse their exact, already-validated coordinate handling.

Heavy dependencies — ``onnxruntime``, ``mediapipe``, ``cv2``, and the
``cv2``-importing ``src.benchmark.contracts`` — are imported lazily INSIDE the methods that need
them, so importing this module (and ``infer_server``) never requires any of that stack. Only
``numpy`` and the pure :class:`~src.interaction.smoothing.KeypointSmoother` are touched at import.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Protocol

import numpy as np

from src.contracts import NUM_KEYPOINTS

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from collections.abc import Callable

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers per python-coding-standards.md)                             #
# --------------------------------------------------------------------------------------------- #
COORD_DIM_2D: int = 2  # crop-relative (x, y); the uniform predict_crop output width
PROVIDER_CNN: str = "cnn"
PROVIDER_MEDIAPIPE: str = "mediapipe"
LIVE_PROVIDER_NAMES: tuple[str, ...] = (PROVIDER_CNN, PROVIDER_MEDIAPIPE)

# Dummy fields for the throwaway BenchmarkSample the MediaPipe wrapper builds around a raw
# live crop: those providers only read ``crop_bgr``, so ground-truth / visibility / path are inert.
_DUMMY_VISIBLE_FLAG: float = 1.0
_DUMMY_IMAGE_PATH: str = ""
# Crop-relative coordinate bounds + the centre returned on a (degenerate) no-output miss.
_CROP_CENTRE: float = 0.5
_NORM_MIN: float = 0.0
_NORM_MAX: float = 1.0


# Crop-relative keypoints + an optional per-joint relative depth. ``z`` is ``None`` for providers
# (the CNN) that emit no depth channel.
PredictCropResult = tuple[np.ndarray, "np.ndarray | None"]


class LivePoseProvider(Protocol):
    """Uniform live pose source: one raw BGR crop -> crop-relative keypoints (+ optional depth)."""

    def predict_crop(self, crop_bgr: np.ndarray) -> PredictCropResult:
        """Return ``[NUM_KEYPOINTS, 2]`` crop-relative xy and a ``[NUM_KEYPOINTS]`` z (or None)."""
        ...


# --------------------------------------------------------------------------------------------- #
# CNN (existing ONNX path)                                                                       #
# --------------------------------------------------------------------------------------------- #
class CnnOnnxLiveProvider:
    """Wrap a callable that runs the existing ONNX pose forward into the live-provider contract.

    This preserves the worker's original ``cnn`` behaviour: ``infer_server`` keeps owning the ONNX
    session and its (temporal-aware) forward pass, and hands this provider a ``forward_fn`` that
    maps a right-oriented crop to the flat ``NUM_KEYPOINTS * coord_dim`` keypoint list. The provider
    reshapes that to ``[NUM_KEYPOINTS, 2]`` (dropping any trailing ``z`` for parity with the other
    providers' ``xy`` output) and returns ``None`` for the depth hook — the CNN estimator carries no
    MediaPipe-style relative depth.

    Args:
        forward_fn: maps a ``CROP_SIZE x CROP_SIZE`` right-oriented BGR crop to the flat
            ``NUM_KEYPOINTS * coord_dim`` keypoint list (the worker's own ONNX forward).
        coord_dim: keypoint coordinate dimension the ``forward_fn`` emits (2 or 3).
    """

    def __init__(self, forward_fn: Callable[[np.ndarray], list[float]], *, coord_dim: int) -> None:
        self._forward_fn = forward_fn
        self._coord_dim = coord_dim
        self.name = PROVIDER_CNN

    def predict_crop(self, crop_bgr: np.ndarray) -> PredictCropResult:
        """Run the ONNX forward; return ``[NUM_KEYPOINTS, 2]`` crop-relative ``xy`` and ``None``."""
        flat = self._forward_fn(crop_bgr)
        grid = np.asarray(flat, dtype=np.float32).reshape(NUM_KEYPOINTS, self._coord_dim)
        keypoints_xy = np.ascontiguousarray(grid[:, :COORD_DIM_2D], dtype=np.float32)
        return keypoints_xy, None


# --------------------------------------------------------------------------------------------- #
# MediaPipe — wrap the bake-off provider                                                         #
# --------------------------------------------------------------------------------------------- #
def _no_detection() -> PredictCropResult:
    """The shared 'no detection' result: a centre-filled ``[21, 2]`` grid and no depth channel.

    Returned on a no-output miss or the disabled (failed-import) path, so a degraded provider yields
    the SAME benign sentinel the worker already handles for a miss — never a raise.
    """
    centre = np.full((NUM_KEYPOINTS, COORD_DIM_2D), _CROP_CENTRE, dtype=np.float32)
    return centre, None


def _wrap_crop_as_sample(crop_bgr: np.ndarray) -> object:
    """Wrap a raw live crop in a throwaway :class:`BenchmarkSample` for the bake-off providers.

    The benchmark providers' ``predict`` / ``predict_xyz`` read only ``sample.crop_bgr``; ground
    truth, visibility, and path are inert here, so they get dummy values. Imported lazily because
    ``src.benchmark.contracts`` imports ``cv2`` at module top.
    """
    from src.benchmark.contracts import BenchmarkSample

    dummy_gt = np.zeros((NUM_KEYPOINTS, COORD_DIM_2D), dtype=np.float32)
    dummy_vis = np.full(NUM_KEYPOINTS, _DUMMY_VISIBLE_FLAG, dtype=np.float32)
    return BenchmarkSample(
        crop_bgr=crop_bgr,
        gt_keypoints=dummy_gt,
        visibility=dummy_vis,
        image_path=_DUMMY_IMAGE_PATH,
    )


class MediaPipeLiveProvider:
    """Live wrapper around :class:`~src.benchmark.providers_mediapipe.MediaPipePoseProvider`.

    MediaPipe emits a relative depth channel, so this provider surfaces ``z`` via the provider's
    ``predict_xyz`` for the 3D pinch hook. The landmarker is built lazily on first prediction.
    """

    def __init__(self) -> None:
        self._provider: object | None = None
        self.name = PROVIDER_MEDIAPIPE

    def _ensure_provider(self) -> object:
        """Build the underlying MediaPipe provider on first use (lazy heavy import)."""
        if self._provider is None:
            from src.benchmark.providers_mediapipe import MediaPipePoseProvider

            self._provider = MediaPipePoseProvider()
        return self._provider

    def predict_crop(self, crop_bgr: np.ndarray) -> PredictCropResult:
        """Run MediaPipe on one crop -> ``([21, 2]`` crop-relative ``xy``, ``[21]`` relative z)."""
        provider = self._ensure_provider()
        sample = _wrap_crop_as_sample(crop_bgr)
        xyz = provider.predict_xyz(sample)  # type: ignore[attr-defined]
        if xyz is None:  # provider's documented miss policy already returns a centre, never None
            keypoints = provider.predict(sample)  # type: ignore[attr-defined]
            keypoints_xy = np.ascontiguousarray(
                np.asarray(keypoints, dtype=np.float32)[:, :COORD_DIM_2D]
            )
            return keypoints_xy, None
        xyz_array = np.asarray(xyz, dtype=np.float32)
        keypoints_xy = np.ascontiguousarray(xyz_array[:, :COORD_DIM_2D])
        keypoints_z = np.ascontiguousarray(xyz_array[:, COORD_DIM_2D])
        return keypoints_xy, keypoints_z


# --------------------------------------------------------------------------------------------- #
# Factory                                                                                        #
# --------------------------------------------------------------------------------------------- #
def build_pose_provider(
    name: str,
    *,
    onnx_path: str,
    coord_dim: int,
    temporal: bool | None,
    seq_len: int,
    forward_fn: Callable[[np.ndarray], list[float]] | None = None,
) -> LivePoseProvider:
    """Build the live pose provider selected by ``name`` (``cnn`` / ``mediapipe``).

    The ``cnn`` provider wraps the worker's own ONNX forward (``forward_fn``); the ``onnx_path`` /
    ``coord_dim`` / ``temporal`` / ``seq_len`` arguments describe that session and are accepted
    uniformly so the worker can hand the same descriptor for any provider. The ``mediapipe``
    provider ignores the ONNX descriptor (it brings its own weights) and imports its heavy stack
    lazily on first prediction.

    Args:
        name: provider key, one of :data:`LIVE_PROVIDER_NAMES`.
        onnx_path: path to the CNN pose ONNX (used only by the ``cnn`` provider's ``forward_fn``).
        coord_dim: keypoint coordinate dimension the CNN forward emits (2 or 3).
        temporal: CNN temporal-mode flag (carried for symmetry; the forward owns the window).
        seq_len: CNN temporal clip length (carried for symmetry).
        forward_fn: the worker's ONNX forward, required for the ``cnn`` provider.

    Returns:
        A provider exposing :meth:`predict_crop`.

    Raises:
        ValueError: if ``name`` is unknown, or ``cnn`` is selected without a ``forward_fn``.
    """
    del onnx_path, temporal, seq_len  # accepted for a uniform signature; not needed past the worker
    if name == PROVIDER_CNN:
        if forward_fn is None:
            raise ValueError("the 'cnn' provider requires a forward_fn (the worker's ONNX forward)")
        return CnnOnnxLiveProvider(forward_fn, coord_dim=coord_dim)
    if name == PROVIDER_MEDIAPIPE:
        return MediaPipeLiveProvider()
    raise ValueError(f"unknown pose provider {name!r}; expected one of {LIVE_PROVIDER_NAMES}")
