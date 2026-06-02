"""Geometric + photometric augmentation for hand-pose training samples.

:class:`AugmentedPoseDataset` wraps any base :class:`torch.utils.data.Dataset` whose ``__getitem__``
returns the HOT3D training schema (``{crop, keypoints, visibility}``; see
:mod:`src.data.hot3d_dataset`) and returns the SAME schema with a per-sample, deterministic
augmentation applied:

* **Geometric.** A SINGLE affine (rotation + isotropic scale + translation, **no flip** — the model
  only ever sees right hands) is built once in pixel space and applied to BOTH the crop
  (``cv2.warpAffine``) and the keypoints (``M @ [x*S, y*S, 1]``), guaranteeing they stay aligned.
  Keypoints that land outside ``[0, 1]`` after the transform have their visibility zeroed FIRST,
  then their coordinates are clamped back into ``[0, 1]``.
* **Photometric.** Brightness / contrast / hue jitter is applied to the crop only; keypoints and
  visibility are untouched by it.

Determinism: the augmentation parameters for sample ``index`` come from a per-sample RNG seeded by
``(seed, index)``, so a given ``(seed, index)`` always yields the identical output — required by the
unit tests.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.contracts import CROP_SIZE
from src.data.hot3d_dataset import (
    SAMPLE_KEY_CROP,
    SAMPLE_KEY_KEYPOINTS,
    SAMPLE_KEY_VISIBILITY,
)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers per python-coding-standards.md)                              #
# --------------------------------------------------------------------------------------------- #
PIXEL_MAX: float = 255.0  # 8-bit value range
NORM_MIN: float = 0.0  # normalized-coordinate lower bound
NORM_MAX: float = 1.0  # normalized-coordinate upper bound
INVISIBLE_FLAG: float = 0.0  # visibility for an out-of-frame keypoint
CROP_CENTER: float = CROP_SIZE / 2.0  # rotation/scale pivot (pixels)
AFFINE_ROWS: int = 2  # cv2 affine matrix is 2x3
HOMOGENEOUS_ONE: float = 1.0  # appended to (x, y) for the affine multiply
SCALE_BASE: float = 1.0  # scale jitter is multiplicative around 1.0
HUE_MAX_OPENCV: float = 180.0  # OpenCV encodes hue in [0, 180) for 8-bit HSV
CONTRAST_BASE: float = 1.0  # contrast jitter is multiplicative around 1.0
HSV_HUE_CHANNEL: int = 0
HSV_SAT_CHANNEL: int = 1
HSV_VAL_CHANNEL: int = 2

# Defaults (also the public __init__ defaults; named so they appear once).
DEFAULT_ROTATION_DEG: float = 18.0
DEFAULT_SCALE_JITTER: float = 0.2
DEFAULT_TRANSLATE_FRAC: float = 0.1
DEFAULT_COLOR_JITTER: float = 0.2
DEFAULT_SEED: int = 0


def _crop_tensor_to_uint8_hwc(crop_chw: torch.Tensor) -> np.ndarray:
    """Convert a ``[C, S, S]`` float ``[0, 1]`` crop tensor to a ``[S, S, C]`` uint8 array."""
    hwc = crop_chw.detach().cpu().permute(1, 2, 0).numpy()
    scaled = np.clip(hwc * PIXEL_MAX, 0.0, PIXEL_MAX)
    return np.ascontiguousarray(scaled.astype(np.uint8))


def _uint8_hwc_to_crop_tensor(crop_hwc: np.ndarray) -> torch.Tensor:
    """Convert a ``[S, S, C]`` uint8 array back to a ``[C, S, S]`` float ``[0, 1]`` tensor."""
    chw = np.ascontiguousarray(crop_hwc.transpose(2, 0, 1))
    return torch.from_numpy(chw).float() / PIXEL_MAX


class AffineParams:
    """Immutable bundle of geometric-augmentation magnitudes (named to avoid a long signature)."""

    __slots__ = ("rotation_deg", "scale_jitter", "translate_frac")

    def __init__(
        self, rotation_deg: float, scale_jitter: float, translate_frac: float
    ) -> None:
        self.rotation_deg = rotation_deg
        self.scale_jitter = scale_jitter
        self.translate_frac = translate_frac


def _build_affine(rng: np.random.Generator, params: AffineParams) -> np.ndarray:
    """Build one ``2x3`` forward affine matrix (rotation + scale about the center + translation)."""
    angle_deg = float(rng.uniform(-params.rotation_deg, params.rotation_deg))
    scale = SCALE_BASE + float(rng.uniform(-params.scale_jitter, params.scale_jitter))
    matrix = cv2.getRotationMatrix2D((CROP_CENTER, CROP_CENTER), angle_deg, scale)
    max_shift = params.translate_frac * float(CROP_SIZE)
    matrix[0, 2] += float(rng.uniform(-max_shift, max_shift))
    matrix[1, 2] += float(rng.uniform(-max_shift, max_shift))
    return matrix


def _apply_affine_to_keypoints(
    keypoints_norm: np.ndarray, affine: np.ndarray
) -> np.ndarray:
    """Apply the pixel-space affine to normalized keypoints, returning new normalized coords.

    ``keypoints_norm``: ``[K, 2]`` in ``[0, 1]``. Scaled to pixels, multiplied by the SAME forward
    ``affine`` used for the image, then divided back by ``CROP_SIZE``.
    """
    pixels = keypoints_norm * float(CROP_SIZE)
    ones = np.full((pixels.shape[0], 1), HOMOGENEOUS_ONE, dtype=np.float64)
    homogeneous = np.concatenate([pixels.astype(np.float64), ones], axis=1)  # [K, 3]
    transformed = homogeneous @ affine.T  # [K, 2]
    return (transformed / float(CROP_SIZE)).astype(np.float32)


def _photometric_jitter(
    crop_hwc: np.ndarray, rng: np.random.Generator, color_jitter: float
) -> np.ndarray:
    """Apply brightness / contrast / hue jitter to a ``[S, S, 3]`` uint8 RGB crop."""
    brightness = SCALE_BASE + float(rng.uniform(-color_jitter, color_jitter))
    contrast = CONTRAST_BASE + float(rng.uniform(-color_jitter, color_jitter))
    work = crop_hwc.astype(np.float32)
    mean = float(work.mean())
    work = (work - mean) * contrast + mean * brightness
    work = np.clip(work, 0.0, PIXEL_MAX).astype(np.uint8)

    hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue_shift = float(rng.uniform(-color_jitter, color_jitter)) * HUE_MAX_OPENCV
    hsv[:, :, HSV_HUE_CHANNEL] = (hsv[:, :, HSV_HUE_CHANNEL] + hue_shift) % HUE_MAX_OPENCV
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return np.ascontiguousarray(rgb)


class AugmentedPoseDataset(Dataset[dict[str, torch.Tensor]]):
    """Deterministic geometric + photometric augmentation wrapper around a base pose dataset.

    Args:
        base: a dataset whose samples follow the HOT3D schema (``{crop, keypoints, visibility}``).
        rotation_deg: max absolute rotation (degrees) for the affine.
        scale_jitter: max absolute multiplicative scale deviation from 1.0.
        translate_frac: max absolute translation as a fraction of ``CROP_SIZE``.
        color_jitter: max absolute brightness/contrast/hue jitter magnitude.
        seed: base seed; the per-sample RNG is seeded by ``(seed, index)``.
    """

    def __init__(
        self,
        base: Dataset[dict[str, torch.Tensor]],
        *,
        rotation_deg: float = DEFAULT_ROTATION_DEG,
        scale_jitter: float = DEFAULT_SCALE_JITTER,
        translate_frac: float = DEFAULT_TRANSLATE_FRAC,
        color_jitter: float = DEFAULT_COLOR_JITTER,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self._base = base
        self._affine_params = AffineParams(rotation_deg, scale_jitter, translate_frac)
        self._color_jitter = color_jitter
        self._seed = seed

    def __len__(self) -> int:
        return len(self._base)  # type: ignore[arg-type]

    def _rng_for(self, index: int) -> np.random.Generator:
        """Per-sample RNG seeded by ``(seed, index)`` for reproducible augmentation."""
        return np.random.default_rng((self._seed, index))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self._base[index]
        crop_chw = sample[SAMPLE_KEY_CROP]
        keypoints = sample[SAMPLE_KEY_KEYPOINTS].detach().cpu().numpy().astype(np.float32)
        visibility = sample[SAMPLE_KEY_VISIBILITY].detach().cpu().numpy().astype(np.float32).copy()

        rng = self._rng_for(index)
        affine = _build_affine(rng, self._affine_params)

        crop_hwc = _crop_tensor_to_uint8_hwc(crop_chw)
        warped = cv2.warpAffine(
            crop_hwc,
            affine,
            (CROP_SIZE, CROP_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        jittered = _photometric_jitter(warped, rng, self._color_jitter)

        new_keypoints = _apply_affine_to_keypoints(keypoints, affine)
        # Out-of-frame after the transform -> zero visibility FIRST, then clamp coords into [0, 1].
        inside = (
            (new_keypoints[:, 0] >= NORM_MIN)
            & (new_keypoints[:, 0] <= NORM_MAX)
            & (new_keypoints[:, 1] >= NORM_MIN)
            & (new_keypoints[:, 1] <= NORM_MAX)
        )
        visibility = np.where(inside, visibility, INVISIBLE_FLAG).astype(np.float32)
        new_keypoints = np.clip(new_keypoints, NORM_MIN, NORM_MAX).astype(np.float32)

        return {
            SAMPLE_KEY_CROP: _uint8_hwc_to_crop_tensor(jittered),
            SAMPLE_KEY_KEYPOINTS: torch.from_numpy(np.ascontiguousarray(new_keypoints)),
            SAMPLE_KEY_VISIBILITY: torch.from_numpy(np.ascontiguousarray(visibility)),
        }
