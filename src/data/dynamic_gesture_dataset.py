"""Datasets for the temporal dynamic (motion) gesture classifier.

Two datasets share one sample schema — ``{SAMPLE_KEY_KEYPOINT_CLIP: [seq_len, 42] float,
SAMPLE_KEY_LABEL: int}`` — so the training loop is dataset-agnostic:

* :class:`SyntheticDynamicGestureDataset` procedurally animates a plausible base hand pose into a
  labeled keypoint trajectory for each of the 8 dynamic classes. It needs no external data and is
  the BOOTSTRAP training set (no Jester download required).
* :class:`JesterKeypointDataset` reads pre-extracted per-clip keypoint ``.npy`` arrays plus a label
  manifest (produced by ``src.extract_jester_keypoints`` after the user downloads the Jester
  dataset), maps each Jester class to our dynamic index, and pads/truncates to ``seq_len``.

The coordinate layout is the contract's flattened 2-D keypoint vector ``[x0, y0, x1, y1, ...]`` for
the 21 keypoints (crop-relative, normalized to ``[0, 1]``), matching ``ONNX_INPUT_NAME_DYNAMIC``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.contracts import (
    DYNAMIC_GESTURE_CLASSES,
    KEYPOINT_NAMES,
    NUM_DYNAMIC_GESTURE_CLASSES,
    NUM_KEYPOINTS,
)
from src.data.hagrid_dataset import SAMPLE_KEY_LABEL  # reuse the shared integer-label key

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Public sample-schema keys (no magic strings leak into bodies)                                  #
# --------------------------------------------------------------------------------------------- #
SAMPLE_KEY_KEYPOINT_CLIP: str = "keypoint_clip"  # [seq_len, 42] float keypoint trajectory
# SAMPLE_KEY_LABEL is re-exported from hagrid_dataset so every classifier shares one label key.
__all__ = [
    "FLIP_LABEL_SWAP",
    "JESTER_TO_DYNAMIC",
    "SAMPLE_KEY_KEYPOINT_CLIP",
    "SAMPLE_KEY_LABEL",
    "JesterKeypointDataset",
    "SyntheticDynamicGestureDataset",
    "flip_clip_horizontal",
]

# --------------------------------------------------------------------------------------------- #
# Keypoint layout constants (the flattened [x0,y0,...] convention)                               #
# --------------------------------------------------------------------------------------------- #
COORD_DIM_2D: int = 2  # the dynamic clip is always 2-D keypoints
KEYPOINT_FEATURE_DIM: int = NUM_KEYPOINTS * COORD_DIM_2D  # 42

# Indices of the animated keypoints within the canonical 21-keypoint layout.
WRIST_INDEX: int = KEYPOINT_NAMES.index("WRIST")
THUMB_TIP_INDEX: int = KEYPOINT_NAMES.index("THUMB_TIP")
INDEX_TIP_INDEX: int = KEYPOINT_NAMES.index("INDEX_FINGER_TIP")

# --------------------------------------------------------------------------------------------- #
# Synthetic-animation constants (named — no bare literals in the body)                           #
# --------------------------------------------------------------------------------------------- #
# A plausible relaxed-hand base pose: the 21 keypoints laid out around a centered palm in the
# [0, 1] crop. Coordinates are (x, y) per keypoint, roughly anatomically ordered (wrist at bottom,
# fingertips toward the top). These are nominal positions; per-sample noise + the per-class
# animation perturb them.
_BASE_POSE_XY: tuple[tuple[float, float], ...] = (
    (0.50, 0.92),  # WRIST
    (0.40, 0.82),  # THUMB_CMC
    (0.34, 0.74),  # THUMB_MCP
    (0.30, 0.66),  # THUMB_IP
    (0.27, 0.58),  # THUMB_TIP
    (0.44, 0.60),  # INDEX_FINGER_MCP
    (0.43, 0.48),  # INDEX_FINGER_PIP
    (0.42, 0.38),  # INDEX_FINGER_DIP
    (0.42, 0.30),  # INDEX_FINGER_TIP
    (0.52, 0.58),  # MIDDLE_FINGER_MCP
    (0.52, 0.45),  # MIDDLE_FINGER_PIP
    (0.52, 0.34),  # MIDDLE_FINGER_DIP
    (0.52, 0.26),  # MIDDLE_FINGER_TIP
    (0.60, 0.60),  # RING_FINGER_MCP
    (0.61, 0.48),  # RING_FINGER_PIP
    (0.62, 0.39),  # RING_FINGER_DIP
    (0.62, 0.31),  # RING_FINGER_TIP
    (0.68, 0.64),  # PINKY_MCP
    (0.70, 0.54),  # PINKY_PIP
    (0.71, 0.46),  # PINKY_DIP
    (0.72, 0.40),  # PINKY_TIP
)

_IDLE_JITTER_STD: float = 0.004  # tiny per-frame noise for the "no motion" idle class
_SAMPLE_NOISE_STD: float = 0.010  # per-sample augmentation noise added to every keypoint
_BASE_POSE_OFFSET_STD: float = 0.020  # per-sample static offset of the whole base pose
_PINCH_SPREAD_MAX: float = 0.18  # max thumb<->index travel for zoom in/out over the clip
_SWIPE_TRAVEL_MAX: float = 0.30  # max whole-hand translation over a swipe clip
_CLICK_DEPTH_MAX: float = 0.12  # index-finger down-then-up excursion for the click class
_COORD_MIN: float = 0.0  # crop-relative coordinates are clamped to [0, 1]
_COORD_MAX: float = 1.0

DEFAULT_SEQ_LEN: int = 16  # default clip length (matches the trainer default)
_HALF: float = 0.5  # midpoint used to split a click into down then up


# --------------------------------------------------------------------------------------------- #
# Jester -> dynamic-class mapping                                                                #
# --------------------------------------------------------------------------------------------- #
# Maps a Jester gesture label (verbatim folder/manifest string) to our dynamic-class NAME. Any
# Jester class not listed here (and Jester's "Doing other things" / "No gesture") falls back to
# ``idle`` in :meth:`JesterKeypointDataset._label_to_index`.
JESTER_TO_DYNAMIC: dict[str, str] = {
    "Zooming In With Two Fingers": "zoom_in",
    "Zooming Out With Two Fingers": "zoom_out",
    "Zooming In With Full Hand": "zoom_in",
    "Zooming Out With Full Hand": "zoom_out",
    "Swiping Left": "swipe_left",
    "Swiping Right": "swipe_right",
    "Swiping Up": "swipe_up",
    "Swiping Down": "swipe_down",
    "Pushing Hand Away": "click",
    "Pulling Hand In": "click",
    "Doing other things": "idle",
    "No gesture": "idle",
}

# Manifest field names written by ``src.extract_jester_keypoints`` (literals appear once).
MANIFEST_FILENAME: str = "manifest.json"
MANIFEST_KEY_NPY_PATH: str = "npy_path"
MANIFEST_KEY_LABEL: str = "jester_label"


def _class_name_to_index(class_name: str) -> int:
    """Map a dynamic-class NAME to its contract integer id (``DYNAMIC_GESTURE_CLASSES`` index)."""
    return DYNAMIC_GESTURE_CLASSES.index(class_name)


# --------------------------------------------------------------------------------------------- #
# Horizontal-flip (chirality) equivariance augmentation                                          #
# --------------------------------------------------------------------------------------------- #
# The pose model is right-hand-only; a LEFT hand reaches the dynamic recognizer as un-mirrored
# mirror-image geometry. A model trained only on the right-handed base pose therefore reads a
# left-hand ``zoom_in`` (thumb/index spreading) as ``zoom_out`` and a left-hand ``swipe_left`` as a
# right-hand ``swipe_right`` — the live "wrong direction" failure. Training with a random horizontal
# flip (``x -> 1 - x``) makes the recognizer chirality-correct for BOTH hands. A flip is an
# EQUIVARIANCE, not an invariance: it physically reverses the left/right axis, so the lateral swipe
# labels must swap while the axis-symmetric classes (zoom/click/idle and the vertical swipes) keep
# their label.
_FLIP_LABEL_SWAP_NAMES: tuple[tuple[str, str], ...] = (
    ("swipe_left", "swipe_right"),
    ("swipe_right", "swipe_left"),
)
FLIP_LABEL_SWAP: dict[int, int] = {
    _class_name_to_index(original): _class_name_to_index(swapped)
    for original, swapped in _FLIP_LABEL_SWAP_NAMES
}

_FLIP_PROBABILITY: float = 0.5
# Per-sample geometric jitter applied when ``augment`` is on, so the procedurally-clean synthetic
# clips better cover the real MediaPipe keypoint distribution the live model actually sees.
_AUG_SCALE_MIN: float = 0.85
_AUG_SCALE_MAX: float = 1.15
_AUG_ROTATION_MAX_RAD: float = 0.20  # ~11.5 degrees of in-plane rotation about the pose centroid


def flip_clip_horizontal(flat_clip: np.ndarray, label: int) -> tuple[np.ndarray, int]:
    """Mirror a ``[T, 42]`` flattened clip across the vertical axis and remap its label.

    ``x -> 1 - x`` on every keypoint's x coordinate (even columns of the ``[x0, y0, x1, y1, ...]``
    layout); the y coordinates are untouched. The returned label is the original's left/right swap
    via :data:`FLIP_LABEL_SWAP` (``swipe_left <-> swipe_right``), or the original label unchanged for
    axis-symmetric classes.
    """
    flipped = flat_clip.copy()
    flipped[:, 0::COORD_DIM_2D] = _COORD_MAX - flipped[:, 0::COORD_DIM_2D]
    return flipped, FLIP_LABEL_SWAP.get(label, label)


class SyntheticDynamicGestureDataset(Dataset[dict[str, torch.Tensor]]):
    """Procedurally generated labeled keypoint trajectories for the 8 dynamic classes.

    Each sample is a ``[seq_len, 42]`` float clip plus its integer class id. A relaxed base hand
    pose is animated according to the sample's class — thumb/index spreading apart (``zoom_in``) or
    together (``zoom_out``), a pinch down-then-up (``click``), a whole-hand translation
    (``swipe_*``), or small jitter (``idle``) — then per-sample offset + noise are added so the
    classifier sees a varied distribution. Coordinates are flattened ``[x0, y0, x1, y1, ...]`` and
    clamped to ``[0, 1]``. This matches the rule detector's convention (spreading == ``zoom_in``).
    """

    def __init__(
        self,
        num_samples: int,
        seq_len: int = DEFAULT_SEQ_LEN,
        coord_dim: int = COORD_DIM_2D,
        seed: int = 0,
        augment: bool = False,
    ) -> None:
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1; got {num_samples}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1; got {seq_len}")
        if coord_dim != COORD_DIM_2D:
            raise ValueError(f"dynamic gesture clips are 2-D; coord_dim must be 2, got {coord_dim}")
        self._num_samples = num_samples
        self._seq_len = seq_len
        self._coord_dim = coord_dim
        self._seed = seed
        self._augment = augment
        self._base_pose = np.asarray(_BASE_POSE_XY, dtype=np.float32)  # [21, 2]
        # Assign a class to each sample round-robin so every class is represented uniformly.
        self._labels = np.arange(num_samples, dtype=np.int64) % NUM_DYNAMIC_GESTURE_CLASSES

    def __len__(self) -> int:
        return self._num_samples

    def labels(self) -> list[int]:
        """Every sample's integer class id, without animating clips (for class-weight stats)."""
        return [int(label) for label in self._labels]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if not 0 <= index < self._num_samples:
            raise IndexError(f"index {index} out of range for {self._num_samples} samples")
        label = int(self._labels[index])
        rng = np.random.default_rng(self._seed + index)  # deterministic per (seed, index)
        clip = self._animate(label, rng)  # [seq_len, 21, 2]
        flat = clip.reshape(self._seq_len, KEYPOINT_FEATURE_DIM)  # [seq_len, 42]
        if self._augment and rng.random() < _FLIP_PROBABILITY:
            flat, label = flip_clip_horizontal(flat, label)  # chirality equivariance (+ swipe swap)
        return {
            SAMPLE_KEY_KEYPOINT_CLIP: torch.from_numpy(np.ascontiguousarray(flat)),
            SAMPLE_KEY_LABEL: label,
        }

    def _animate(self, label: int, rng: np.random.Generator) -> np.ndarray:
        """Build a ``[seq_len, 21, 2]`` trajectory for ``label`` with per-sample augmentation."""
        class_name = DYNAMIC_GESTURE_CLASSES[label]
        # Per-sample static offset of the whole base pose, then broadcast across time.
        offset = rng.normal(0.0, _BASE_POSE_OFFSET_STD, size=(1, COORD_DIM_2D)).astype(np.float32)
        base = self._base_pose + offset  # [21, 2]
        clip = np.repeat(base[None, :, :], self._seq_len, axis=0)  # [seq_len, 21, 2]
        # progress[t] goes 0 -> 1 across the clip (1.0 for a single-frame clip).
        progress = np.linspace(0.0, 1.0, self._seq_len, dtype=np.float32)

        if class_name in ("zoom_in", "zoom_out"):
            clip = self._apply_pinch(clip, progress, spreading=class_name == "zoom_in")
        elif class_name == "click":
            clip = self._apply_click(clip, progress)
        elif class_name.startswith("swipe_"):
            clip = self._apply_swipe(clip, progress, direction=class_name)
        else:  # idle: just jitter the held pose
            clip = clip + rng.normal(0.0, _IDLE_JITTER_STD, size=clip.shape).astype(np.float32)

        if self._augment:
            clip = self._augment_geometry(clip, rng)

        clip = clip + rng.normal(0.0, _SAMPLE_NOISE_STD, size=clip.shape).astype(np.float32)
        return np.clip(clip, _COORD_MIN, _COORD_MAX)

    @staticmethod
    def _augment_geometry(clip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Randomly scale + rotate the whole ``[seq_len, 21, 2]`` clip about its centroid.

        A small per-sample similarity transform (uniform scale + in-plane rotation) widens the
        otherwise procedurally-rigid synthetic distribution toward the real MediaPipe keypoints the
        live recognizer sees. The motion direction is preserved (the transform is applied to every
        frame identically), so class labels are unaffected.
        """
        centroid = np.asarray(clip.reshape(-1, COORD_DIM_2D).mean(axis=0), dtype=np.float32)  # [2]
        scale = float(rng.uniform(_AUG_SCALE_MIN, _AUG_SCALE_MAX))
        theta = float(rng.uniform(-_AUG_ROTATION_MAX_RAD, _AUG_ROTATION_MAX_RAD))
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)  # [2, 2]
        centered = (clip - centroid) * scale  # [seq_len, 21, 2]
        rotated = centered @ rotation.T  # rotate each (x, y) about the centroid
        return np.asarray(rotated + centroid, dtype=np.float32)

    def _apply_pinch(
        self, clip: np.ndarray, progress: np.ndarray, *, spreading: bool
    ) -> np.ndarray:
        """Move thumb tip and index tip apart (spreading=zoom_in) or together over the clip."""
        travel = progress * _PINCH_SPREAD_MAX  # [seq_len]
        sign = 1.0 if spreading else -1.0
        # Thumb tip drifts left/up, index tip drifts right/up by the same magnitude.
        clip[:, THUMB_TIP_INDEX, 0] -= sign * travel
        clip[:, INDEX_TIP_INDEX, 0] += sign * travel
        return clip

    def _apply_click(self, clip: np.ndarray, progress: np.ndarray) -> np.ndarray:
        """Index tip moves down (toward the wrist) then back up — a pinch/press gesture."""
        # depth peaks at the clip midpoint: down for the first half, back up for the second.
        depth = (1.0 - np.abs(progress - _HALF) / _HALF) * _CLICK_DEPTH_MAX  # [seq_len]
        clip[:, INDEX_TIP_INDEX, 1] += depth  # +y is downward in the crop frame
        return clip

    def _apply_swipe(
        self, clip: np.ndarray, progress: np.ndarray, *, direction: str
    ) -> np.ndarray:
        """Translate the WHOLE hand along the swipe axis over the clip."""
        travel = progress * _SWIPE_TRAVEL_MAX  # [seq_len]
        axis, sign = _SWIPE_AXIS_SIGN[direction]
        clip[:, :, axis] += sign * travel[:, None]
        return clip


# Swipe direction -> (coordinate axis index, travel sign). +x is rightward, +y is downward.
_SWIPE_AXIS_SIGN: dict[str, tuple[int, float]] = {
    "swipe_left": (0, -1.0),
    "swipe_right": (0, 1.0),
    "swipe_up": (1, -1.0),
    "swipe_down": (1, 1.0),
}


class JesterKeypointDataset(Dataset[dict[str, torch.Tensor]]):
    """Pre-extracted Jester keypoint clips mapped to the dynamic-class label space.

    Reads a ``manifest.json`` (written by ``src.extract_jester_keypoints``) listing
    ``(npy_path, jester_label)`` entries from ``keypoints_dir``. Each ``.npy`` is a per-clip
    keypoint array of shape ``[T, 42]`` or ``[T, 21, 2]``; it is flattened to ``[T, 42]`` and
    padded (edge-repeat) or truncated to ``seq_len``. The Jester label is mapped to our dynamic
    index via :data:`JESTER_TO_DYNAMIC` (unmapped / no-gesture clips become ``idle``). The dataset
    is read lazily so importing this module never requires Jester or MediaPipe to be present.
    """

    def __init__(
        self, keypoints_dir: str, seq_len: int = DEFAULT_SEQ_LEN, augment: bool = False
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1; got {seq_len}")
        self._seq_len = seq_len
        self._augment = augment
        self._root = Path(keypoints_dir)
        self._entries = self._load_manifest(self._root)

    @staticmethod
    def is_available(keypoints_dir: str) -> bool:
        """Whether ``keypoints_dir`` holds a non-empty extracted-keypoint manifest."""
        manifest_path = Path(keypoints_dir) / MANIFEST_FILENAME
        if not manifest_path.is_file():
            return False
        try:
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return isinstance(entries, list) and len(entries) > 0

    @staticmethod
    def _load_manifest(root: Path) -> list[dict[str, str]]:
        """Load + validate the manifest list of ``{npy_path, jester_label}`` entries."""
        manifest_path = root / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Jester manifest missing: {manifest_path}")
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Jester manifest {manifest_path} is empty or malformed")
        return entries

    def __len__(self) -> int:
        return len(self._entries)

    def labels(self) -> list[int]:
        """Every clip's mapped dynamic-class id, without loading the ``.npy`` arrays."""
        return [self._label_to_index(entry[MANIFEST_KEY_LABEL]) for entry in self._entries]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        entry = self._entries[index]
        npy_path = self._root / entry[MANIFEST_KEY_NPY_PATH]
        raw = np.load(npy_path).astype(np.float32)
        flat = self._flatten(raw, npy_path)  # [T, 42]
        clip = self._pad_or_truncate(flat)  # [seq_len, 42]
        label = self._label_to_index(entry[MANIFEST_KEY_LABEL])
        if self._augment:
            # Deterministic per-index flip decision so the augmented dataset stays reproducible.
            if np.random.default_rng(index).random() < _FLIP_PROBABILITY:
                clip, label = flip_clip_horizontal(clip, label)
        return {
            SAMPLE_KEY_KEYPOINT_CLIP: torch.from_numpy(np.ascontiguousarray(clip)),
            SAMPLE_KEY_LABEL: label,
        }

    @staticmethod
    def _flatten(raw: np.ndarray, source: Path) -> np.ndarray:
        """Coerce a ``[T, 42]`` or ``[T, 21, 2]`` array to flattened ``[T, 42]``."""
        if raw.ndim == COORD_DIM_2D and raw.shape[1] == KEYPOINT_FEATURE_DIM:
            return raw
        if raw.ndim == 3 and raw.shape[1:] == (NUM_KEYPOINTS, COORD_DIM_2D):
            return raw.reshape(raw.shape[0], KEYPOINT_FEATURE_DIM)
        raise ValueError(
            f"{source}: expected [T, {KEYPOINT_FEATURE_DIM}] or "
            f"[T, {NUM_KEYPOINTS}, {COORD_DIM_2D}], got shape {raw.shape}"
        )

    def _pad_or_truncate(self, flat: np.ndarray) -> np.ndarray:
        """Pad (edge-repeat the last frame) or truncate ``[T, 42]`` to exactly ``[seq_len, 42]``."""
        num_frames = flat.shape[0]
        if num_frames == self._seq_len:
            return flat
        if num_frames > self._seq_len:
            return flat[: self._seq_len]
        pad_count = self._seq_len - num_frames
        empty_frame = np.zeros((1, KEYPOINT_FEATURE_DIM), dtype=np.float32)
        last_frame = flat[-1:] if num_frames > 0 else empty_frame
        padding = np.repeat(last_frame, pad_count, axis=0)
        return np.concatenate([flat, padding], axis=0)

    @staticmethod
    def _label_to_index(jester_label: str) -> int:
        """Map a Jester label to our dynamic index; unmapped labels fall back to ``idle``."""
        dynamic_name = JESTER_TO_DYNAMIC.get(jester_label, "idle")
        return _class_name_to_index(dynamic_name)
