"""Datasets for the temporal TWO-HAND interaction classifier.

The two-hand interaction model consumes a clip of *both* hands' keypoints and predicts one of the
:data:`~src.contracts.TWO_HAND_INTERACTION_CLASSES` (the "none" negative plus the five two-hand
verbs zoom-in/out, rotate cw/ccw, pan). This is the two-hand sibling of
:mod:`src.data.dynamic_gesture_dataset`; it reuses that module's sample-schema keys so the temporal
training loop stays dataset-agnostic.

Two datasets share one sample schema — ``{SAMPLE_KEY_KEYPOINT_CLIP: [seq_len, 84] float,
SAMPLE_KEY_LABEL: int}``:

* :class:`SyntheticTwoHandGestureDataset` procedurally animates two plausible hands (one left, one
  right of frame center) into a labeled trajectory per class. It needs no external data and is the
  BOOTSTRAP training set.
* :class:`TwoHandKeypointDataset` reads a pre-extracted JSONL of per-frame two-hand keypoints
  (full-frame pixels), groups rows into time-ordered sequences, builds fixed-length windows around
  the rare positive frames (plus a capped subset of "none" windows), and normalizes each keypoint
  by its frame diagonal into the ``[84]`` feature vector.

The per-frame 84-d layout is ``[left 21*(x, y) flattened || right 21*(x, y) flattened]`` with
coordinates divided by the frame diagonal ``sqrt(W^2 + H^2)``; an absent hand contributes 42 zeros.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.contracts import (
    NUM_KEYPOINTS,
    NUM_TWO_HAND_INTERACTION_CLASSES,
    TWO_HAND_FEATURE_DIM,
    TWO_HAND_INTERACTION_CLASSES,
)
from src.data.dynamic_gesture_dataset import SAMPLE_KEY_KEYPOINT_CLIP, SAMPLE_KEY_LABEL

logger = logging.getLogger(__name__)

__all__ = [
    "SyntheticTwoHandGestureDataset",
    "TwoHandKeypointDataset",
]

# --------------------------------------------------------------------------------------------- #
# Keypoint / feature layout constants (no magic numbers leak into bodies)                        #
# --------------------------------------------------------------------------------------------- #
COORD_DIM_2D: int = 2  # the two-hand clip is always 2-D keypoints
SINGLE_HAND_FEATURE_DIM: int = NUM_KEYPOINTS * COORD_DIM_2D  # 42 (one hand's flattened keypoints)
# TWO_HAND_FEATURE_DIM == 84 is the contract dim; fail fast at import if the local layout drifts.
if TWO_HAND_FEATURE_DIM != 2 * SINGLE_HAND_FEATURE_DIM:
    raise RuntimeError(
        f"layout mismatch: TWO_HAND_FEATURE_DIM={TWO_HAND_FEATURE_DIM} != "
        f"2 * {SINGLE_HAND_FEATURE_DIM}"
    )

DEFAULT_SEQ_LEN: int = 16  # default clip length (matches the trainer default)
NONE_CLASS_NAME: str = "none"
NONE_CLASS_INDEX: int = TWO_HAND_INTERACTION_CLASSES.index(NONE_CLASS_NAME)

# --------------------------------------------------------------------------------------------- #
# Extracted-JSONL schema field names (literals appear exactly once)                              #
# --------------------------------------------------------------------------------------------- #
JSONL_KEY_SEQUENCE_ID: str = "sequence_id"
JSONL_KEY_PARTICIPANT_ID: str = "participant_id"
JSONL_KEY_FRAME_INDEX: str = "frame_index"
JSONL_KEY_FRAME_SIZE: str = "frame_size"
JSONL_KEY_LABEL: str = "two_hand_label"
JSONL_KEY_KEYPOINTS_LEFT: str = "keypoints_frame_left"
JSONL_KEY_KEYPOINTS_RIGHT: str = "keypoints_frame_right"

# --------------------------------------------------------------------------------------------- #
# Window-building constants                                                                       #
# --------------------------------------------------------------------------------------------- #
_NONE_TO_POSITIVE_RATIO: float = 3.0  # cap "none" windows to ~3x the positive count
_NONE_SAMPLING_SEED: int = 0  # deterministic "none"-window subsampling
_AUG_JITTER_STD: float = 0.01  # per-window gaussian coord jitter (train augment only)

# --------------------------------------------------------------------------------------------- #
# Synthetic-animation constants (named — no bare literals in the body)                           #
# --------------------------------------------------------------------------------------------- #
_FRAME_CENTER: float = 0.5  # normalized frame center
_HAND_HALF_GAP: float = 0.18  # initial left/right hand offset from center along x
_HAND_SPAN: float = 0.10  # half-extent of a hand's 21-keypoint blob in normalized space
_COORD_MIN: float = 0.0
_COORD_MAX: float = 1.0
_ZOOM_TRAVEL_MAX: float = 0.14  # how far hands move apart/together over a zoom clip
_PAN_TRAVEL_MAX: float = 0.20  # whole-pair translation over a pan clip
_ROTATE_ANGLE_MAX_RAD: float = 0.9  # rotation of the inter-hand line over a rotate clip
_IDLE_JITTER_STD: float = 0.004  # tiny per-frame noise for the "none" class
_SAMPLE_NOISE_STD: float = 0.008  # per-sample augmentation noise added to every keypoint
_SAMPLE_OFFSET_STD: float = 0.02  # per-sample static offset of the whole hand pair


def _class_name_to_index(class_name: str) -> int:
    """Map a two-hand-class NAME to its contract integer id (``TWO_HAND_INTERACTION_CLASSES``)."""
    return TWO_HAND_INTERACTION_CLASSES.index(class_name)


def _as_int(value: object) -> int:
    """Coerce a JSON-decoded numeric/string value to ``int`` (typed JSONL helper)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"expected an int-like JSON value, got {type(value).__name__}")
    return int(value)


def _frame_size(value: object) -> tuple[float, float]:
    """Coerce a JSON ``frame_size`` ``[W, H]`` to ``(width, height)`` floats."""
    if not isinstance(value, (list, tuple)) or len(value) != COORD_DIM_2D:
        raise ValueError(f"frame_size must be [W, H]; got {value!r}")
    width, height = value
    return float(width), float(height)


# --------------------------------------------------------------------------------------------- #
# Extracted-JSONL dataset                                                                         #
# --------------------------------------------------------------------------------------------- #
class TwoHandKeypointDataset(Dataset[dict[str, torch.Tensor]]):
    """Fixed-length two-hand keypoint windows read from an extracted JSONL.

    Rows (one JSON object per line) are grouped by ``sequence_id`` and time-ordered by
    ``frame_index``. The participant set is split deterministically (sorted, sliced by
    ``val_fraction``) so ``split="train"`` and ``split="val"`` share no ``participant_id``. Because
    positive frames are rare, one ``[seq_len, 84]`` window ENDING at each non-"none" frame is built
    (labeled by that frame), plus a deterministically-sampled, capped subset of "none" windows.
    Windows that run before a sequence's start are edge-padded by repeating the first frame. Each
    keypoint is normalized by its frame diagonal ``sqrt(W^2 + H^2)``; an absent hand is 42 zeros.
    """

    def __init__(
        self,
        jsonl_path: str,
        seq_len: int = DEFAULT_SEQ_LEN,
        split: str = "train",
        val_fraction: float = 0.2,
        augment: bool = False,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1; got {seq_len}")
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val'; got {split!r}")
        if not 0.0 <= val_fraction <= 1.0:
            raise ValueError(f"val_fraction must be in [0, 1]; got {val_fraction}")
        self._seq_len = seq_len
        self._split = split
        self._augment = augment and split == "train"  # augment train only

        sequences = self._load_sequences(Path(jsonl_path))
        kept_participants = self._select_participants(sequences, split, val_fraction)
        # Each window is a precomputed [seq_len, 84] float32 array plus its integer label, so
        # ``labels()`` and ``__getitem__`` never re-parse the JSONL.
        self._windows: list[np.ndarray] = []
        self._labels: list[int] = []
        self._build_windows(sequences, kept_participants)

    # ---- public API ---------------------------------------------------------------------- #
    @staticmethod
    def is_available(jsonl_path: str) -> bool:
        """Whether ``jsonl_path`` exists and is a non-empty file."""
        path = Path(jsonl_path)
        try:
            return path.is_file() and path.stat().st_size > 0
        except OSError:
            return False

    def __len__(self) -> int:
        return len(self._windows)

    def labels(self) -> list[int]:
        """Every built window's integer class id (for class-weight stats); no array reload."""
        return list(self._labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if not 0 <= index < len(self._windows):
            raise IndexError(f"index {index} out of range for {len(self._windows)} windows")
        window = self._windows[index]  # [seq_len, 84] float32
        if self._augment:
            rng = np.random.default_rng(index)  # deterministic per-index jitter
            jitter = rng.normal(0.0, _AUG_JITTER_STD, size=window.shape).astype(np.float32)
            window = (window + jitter).astype(np.float32)
        return {
            SAMPLE_KEY_KEYPOINT_CLIP: torch.from_numpy(np.ascontiguousarray(window)),
            SAMPLE_KEY_LABEL: int(self._labels[index]),
        }

    # ---- loading + splitting ------------------------------------------------------------- #
    @staticmethod
    def _load_sequences(path: Path) -> dict[str, list[dict[str, object]]]:
        """Parse the JSONL into ``{sequence_id: [row, ...]}`` time-ordered by ``frame_index``."""
        if not path.is_file():
            raise FileNotFoundError(f"two-hand keypoint JSONL missing: {path}")
        sequences: dict[str, list[dict[str, object]]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            sequences.setdefault(str(row[JSONL_KEY_SEQUENCE_ID]), []).append(row)
        if not sequences:
            raise ValueError(f"two-hand keypoint JSONL {path} contained no rows")
        for rows in sequences.values():
            rows.sort(key=lambda r: _as_int(r[JSONL_KEY_FRAME_INDEX]))
        return sequences

    @staticmethod
    def _select_participants(
        sequences: dict[str, list[dict[str, object]]], split: str, val_fraction: float
    ) -> set[str]:
        """Deterministic participant-wise split; returns the participant ids kept for ``split``."""
        participants = sorted(
            {str(rows[0][JSONL_KEY_PARTICIPANT_ID]) for rows in sequences.values()}
        )
        num_val = round(val_fraction * len(participants))
        val_participants = set(participants[:num_val])
        train_participants = set(participants[num_val:])
        return val_participants if split == "val" else train_participants

    # ---- window construction ------------------------------------------------------------- #
    def _build_windows(
        self, sequences: dict[str, list[dict[str, object]]], kept_participants: set[str]
    ) -> None:
        """Populate ``self._windows`` / ``self._labels`` with positive + capped "none" windows."""
        none_windows: list[np.ndarray] = []
        for rows in sequences.values():
            if str(rows[0][JSONL_KEY_PARTICIPANT_ID]) not in kept_participants:
                continue
            frame_features = [self._frame_to_feature(row) for row in rows]  # list of [84]
            for end_index, row in enumerate(rows):
                label = _class_name_to_index(str(row[JSONL_KEY_LABEL]))
                window = self._window_ending_at(frame_features, end_index)  # [seq_len, 84]
                if label == NONE_CLASS_INDEX:
                    none_windows.append(window)
                else:
                    self._windows.append(window)
                    self._labels.append(label)
        self._append_sampled_none_windows(none_windows)

    def _append_sampled_none_windows(self, none_windows: list[np.ndarray]) -> None:
        """Append a deterministic, capped subset of "none" windows so they don't swamp positives."""
        num_positive = len(self._windows)
        cap = max(1, round(_NONE_TO_POSITIVE_RATIO * num_positive))
        if len(none_windows) <= cap:
            chosen = none_windows
        else:
            rng = np.random.default_rng(_NONE_SAMPLING_SEED)
            indices = np.sort(rng.choice(len(none_windows), size=cap, replace=False))
            chosen = [none_windows[int(i)] for i in indices]
        for window in chosen:
            self._windows.append(window)
            self._labels.append(NONE_CLASS_INDEX)

    def _window_ending_at(self, frame_features: list[np.ndarray], end_index: int) -> np.ndarray:
        """Build a ``[seq_len, 84]`` window ending at ``end_index``; edge-pad before the start."""
        frames: list[np.ndarray] = []
        for offset in range(self._seq_len - 1, -1, -1):
            src_index = end_index - offset
            clamped = src_index if src_index >= 0 else 0  # repeat the first frame before start
            frames.append(frame_features[clamped])
        return np.stack(frames, axis=0).astype(np.float32)  # [seq_len, 84]

    @staticmethod
    def _frame_to_feature(row: dict[str, object]) -> np.ndarray:
        """Build one ``[84]`` feature: ``[left || right]`` keypoints / frame diagonal; absent=0s."""
        width, height = _frame_size(row[JSONL_KEY_FRAME_SIZE])
        diagonal = float(np.hypot(width, height))
        if diagonal <= 0.0:
            raise ValueError(f"non-positive frame diagonal from frame_size=[{width}, {height}]")
        left = TwoHandKeypointDataset._hand_to_normalized(row[JSONL_KEY_KEYPOINTS_LEFT], diagonal)
        right = TwoHandKeypointDataset._hand_to_normalized(row[JSONL_KEY_KEYPOINTS_RIGHT], diagonal)
        return np.concatenate([left, right], axis=0).astype(np.float32)  # [84]

    @staticmethod
    def _hand_to_normalized(keypoints: object, diagonal: float) -> np.ndarray:
        """Flatten + normalize one hand's ``[[x, y]*21]`` by ``diagonal``; ``None`` -> 42 zeros."""
        if keypoints is None:
            return np.zeros(SINGLE_HAND_FEATURE_DIM, dtype=np.float32)
        coords = np.asarray(keypoints, dtype=np.float32)  # [21, 2]
        if coords.shape != (NUM_KEYPOINTS, COORD_DIM_2D):
            raise ValueError(
                f"expected hand keypoints of shape [{NUM_KEYPOINTS}, {COORD_DIM_2D}], "
                f"got {coords.shape}"
            )
        return (coords / diagonal).reshape(SINGLE_HAND_FEATURE_DIM).astype(np.float32)


# --------------------------------------------------------------------------------------------- #
# Synthetic two-hand dataset                                                                      #
# --------------------------------------------------------------------------------------------- #
class SyntheticTwoHandGestureDataset(Dataset[dict[str, torch.Tensor]]):
    """Procedurally generated labeled two-hand trajectories for the 6 interaction classes.

    Each sample is a ``[seq_len, 84]`` float clip plus its integer class id. Two plausible hands are
    placed left and right of frame center in normalized space and animated per class: ``zoom_in``
    moves the hands APART, ``zoom_out`` together, ``rotate_cw``/``rotate_ccw`` rotate the inter-hand
    line (opposite signs), ``pan`` translates both together, and ``none`` only jitters. Coordinates
    are clamped to ``[0, 1]`` and flattened ``[left(42) || right(42)]``. Labels round-robin over the
    classes so every class is represented uniformly; generation is deterministic per (seed, index).
    """

    def __init__(
        self,
        num_samples: int,
        seq_len: int = DEFAULT_SEQ_LEN,
        seed: int = 0,
        augment: bool = False,
    ) -> None:
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1; got {num_samples}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1; got {seq_len}")
        self._num_samples = num_samples
        self._seq_len = seq_len
        self._seed = seed
        self._augment = augment
        self._base_hand = self._build_base_hand()  # [21, 2] blob centered at origin
        # Round-robin a class to every sample so all 6 classes are represented uniformly.
        self._labels = np.arange(num_samples, dtype=np.int64) % NUM_TWO_HAND_INTERACTION_CLASSES

    @staticmethod
    def _build_base_hand() -> np.ndarray:
        """A small fixed 21-keypoint blob centered at the origin (placed later by hand center)."""
        grid = np.linspace(-_HAND_SPAN, _HAND_SPAN, NUM_KEYPOINTS, dtype=np.float32)  # [21]
        xs = grid
        ys = (grid * grid) - (_HAND_SPAN * _HAND_SPAN) / 2.0  # mild curve so it isn't a line
        return np.stack([xs, ys], axis=1).astype(np.float32)  # [21, 2]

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
        clip = self._animate(label, rng)  # [seq_len, 84]
        return {
            SAMPLE_KEY_KEYPOINT_CLIP: torch.from_numpy(np.ascontiguousarray(clip)),
            SAMPLE_KEY_LABEL: label,
        }

    def _animate(self, label: int, rng: np.random.Generator) -> np.ndarray:
        """Build a ``[seq_len, 84]`` two-hand trajectory for ``label`` with per-sample noise."""
        class_name = TWO_HAND_INTERACTION_CLASSES[label]
        progress = np.linspace(0.0, 1.0, self._seq_len, dtype=np.float32)  # 0 -> 1 across the clip
        # Per-sample static offset of the whole hand pair, broadcast across hands.
        offset = rng.normal(0.0, _SAMPLE_OFFSET_STD, size=(COORD_DIM_2D,)).astype(np.float32)
        left_center0 = np.array([_FRAME_CENTER - _HAND_HALF_GAP, _FRAME_CENTER], dtype=np.float32)
        right_center0 = np.array([_FRAME_CENTER + _HAND_HALF_GAP, _FRAME_CENTER], dtype=np.float32)
        left_center0 = left_center0 + offset
        right_center0 = right_center0 + offset

        frames: list[np.ndarray] = []
        for t in range(self._seq_len):
            left_c, right_c = self._centers_at(
                class_name, float(progress[t]), left_center0, right_center0
            )
            left = self._base_hand + left_c  # [21, 2]
            right = self._base_hand + right_c  # [21, 2]
            frame = np.concatenate(
                [left.reshape(SINGLE_HAND_FEATURE_DIM), right.reshape(SINGLE_HAND_FEATURE_DIM)],
                axis=0,
            )  # [84]
            frames.append(frame)
        clip = np.stack(frames, axis=0).astype(np.float32)  # [seq_len, 84]

        noise_std = _IDLE_JITTER_STD if class_name == NONE_CLASS_NAME else _SAMPLE_NOISE_STD
        clip = clip + rng.normal(0.0, noise_std, size=clip.shape).astype(np.float32)
        if self._augment:
            clip = clip + rng.normal(0.0, _AUG_JITTER_STD, size=clip.shape).astype(np.float32)
        return np.clip(clip, _COORD_MIN, _COORD_MAX).astype(np.float32)

    @staticmethod
    def _centers_at(
        class_name: str,
        progress: float,
        left_center0: np.ndarray,
        right_center0: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-class hand-center path: ``(left_center, right_center)`` at this ``progress``."""
        if class_name in ("two_hand_zoom_in", "two_hand_zoom_out"):
            travel = progress * _ZOOM_TRAVEL_MAX
            sign = 1.0 if class_name == "two_hand_zoom_in" else -1.0  # apart vs together
            left = left_center0 - np.array([sign * travel, 0.0], dtype=np.float32)
            right = right_center0 + np.array([sign * travel, 0.0], dtype=np.float32)
            return left, right
        if class_name in ("two_hand_rotate_cw", "two_hand_rotate_ccw"):
            sign = 1.0 if class_name == "two_hand_rotate_cw" else -1.0  # opposite rotation
            angle = sign * progress * _ROTATE_ANGLE_MAX_RAD
            pivot = (left_center0 + right_center0) / 2.0
            cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
            rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
            left = pivot + (left_center0 - pivot) @ rotation.T
            right = pivot + (right_center0 - pivot) @ rotation.T
            return left.astype(np.float32), right.astype(np.float32)
        if class_name == "two_hand_pan":
            shift = np.array([progress * _PAN_TRAVEL_MAX, 0.0], dtype=np.float32)
            return left_center0 + shift, right_center0 + shift
        return left_center0, right_center0  # "none": centers held (frame noise added by caller)


if __name__ == "__main__":  # pragma: no cover - smoke entrypoint
    logging.basicConfig(level=logging.INFO)
    _demo = SyntheticTwoHandGestureDataset(num_samples=NUM_TWO_HAND_INTERACTION_CLASSES, seq_len=8)
    _shape = tuple(_demo[0][SAMPLE_KEY_KEYPOINT_CLIP].shape)
    logger.info("synthetic two-hand sample shape: %s", _shape)
