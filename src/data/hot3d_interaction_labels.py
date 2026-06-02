"""Offline HOT3D auto-labeling for Apple-Vision-Pro-style interaction sequences.

HOT3D contains hand-pose trajectories, not ground-truth interaction labels. This module turns those
trajectories into deterministic pseudo-labels by running the same frame-space pinch/drag/zoom/rotate
detectors used by the live inference pipeline. The output is suitable for bootstrapping a temporal
interaction dataset, then manually reviewing the generated spans.
"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.contracts import INTERACTION_CLASSES, NUM_KEYPOINTS, square_and_pad
from src.data.hot3d_dataset import ARIA_RGB_STREAM_ID, _participant_id_from_dir
from src.interaction.pinch_detector import (
    INDEX_TIP_INDEX,
    THUMB_TIP_INDEX,
    WRIST_INDEX,
    SingleHandInteractionDetector,
    TwoHandInteractionController,
)

logger = logging.getLogger(__name__)

HAND_LEFT: str = "Left"
HAND_RIGHT: str = "Right"
HAND_NAMES: tuple[str, str] = (HAND_LEFT, HAND_RIGHT)
NONE_LABEL: str = INTERACTION_CLASSES[0]

COORD_DIM_2D: int = 2
MIN_VISIBLE_KEYPOINTS_DEFAULT: int = 12

CSV_FIELDNAMES: tuple[str, ...] = (
    "sequence_id",
    "timestamp_ns",
    "frame_index",
    "left_label",
    "left_value",
    "right_label",
    "right_value",
    "two_hand_label",
    "two_hand_value",
)


@dataclass(frozen=True)
class HandObservation:
    """One hand's per-frame geometry needed by the interaction detectors.

    ``keypoints_xy`` are crop-relative normalized coordinates used only for the thumb-index pinch
    distance. ``pinch_point_frame`` is the thumb-index midpoint in the full frame and is what makes
    drag, zoom, and rotate measurable even though hand crops follow the hand. ``keypoints_frame`` is
    the optional full-frame pixel projection of all 21 keypoints (the inverse of the normalization
    that produced ``keypoints_xy``); it is the two-hand keypoint-clip training signal and is left
    ``None`` by the detector-only call sites that never need it.
    """

    keypoints_xy: np.ndarray
    pinch_point_frame: tuple[float, float]
    keypoints_z: np.ndarray | None = None
    visible_keypoints: int | None = None
    keypoints_frame: np.ndarray | None = None

    def __post_init__(self) -> None:
        keypoints_xy = np.asarray(self.keypoints_xy, dtype=np.float64)
        expected_xy_shape = (NUM_KEYPOINTS, COORD_DIM_2D)
        if keypoints_xy.shape != expected_xy_shape:
            raise ValueError(f"keypoints_xy must be {expected_xy_shape}, got {keypoints_xy.shape}")
        if not np.isfinite(keypoints_xy).all():
            raise ValueError("keypoints_xy must be finite")
        object.__setattr__(self, "keypoints_xy", keypoints_xy)

        point = (float(self.pinch_point_frame[0]), float(self.pinch_point_frame[1]))
        if not np.isfinite(point).all():
            raise ValueError("pinch_point_frame must be finite")
        object.__setattr__(self, "pinch_point_frame", point)

        if self.keypoints_z is not None:
            keypoints_z = np.asarray(self.keypoints_z, dtype=np.float64)
            if keypoints_z.shape != (NUM_KEYPOINTS,):
                raise ValueError(f"keypoints_z must be {(NUM_KEYPOINTS,)}, got {keypoints_z.shape}")
            if not np.isfinite(keypoints_z).all():
                raise ValueError("keypoints_z must be finite")
            object.__setattr__(self, "keypoints_z", keypoints_z)

        if self.visible_keypoints is not None and self.visible_keypoints < 0:
            raise ValueError(
                f"visible_keypoints must be non-negative, got {self.visible_keypoints}"
            )

        if self.keypoints_frame is not None:
            keypoints_frame = np.asarray(self.keypoints_frame, dtype=np.float64)
            if keypoints_frame.shape != expected_xy_shape:
                raise ValueError(
                    f"keypoints_frame must be {expected_xy_shape}, got {keypoints_frame.shape}"
                )
            if not np.isfinite(keypoints_frame).all():
                raise ValueError("keypoints_frame must be finite")
            object.__setattr__(self, "keypoints_frame", keypoints_frame)


@dataclass(frozen=True)
class InteractionFrame:
    """One ordered video frame with zero, one, or two hand observations."""

    sequence_id: str
    timestamp_ns: int
    frame_index: int
    frame_size: tuple[int, int]
    hands: Mapping[str, HandObservation]

    def __post_init__(self) -> None:
        if not self.sequence_id:
            raise ValueError("sequence_id must be non-empty")
        width, height = int(self.frame_size[0]), int(self.frame_size[1])
        if width < 1 or height < 1:
            raise ValueError(f"frame_size must be positive, got {self.frame_size}")
        object.__setattr__(self, "frame_size", (width, height))
        object.__setattr__(self, "timestamp_ns", int(self.timestamp_ns))
        object.__setattr__(self, "frame_index", int(self.frame_index))
        unknown_hands = set(self.hands) - set(HAND_NAMES)
        if unknown_hands:
            raise ValueError(f"unknown hand names: {sorted(unknown_hands)}")
        object.__setattr__(self, "hands", dict(self.hands))

    @property
    def participant_id(self) -> str:
        """HOT3D participant id derived from the sequence (directory-name) id."""
        return _participant_id_from_dir(Path(self.sequence_id))


@dataclass(frozen=True)
class InteractionLabelerConfig:
    """Thresholds for reproducing the live interaction detector offline."""

    single_window_frames: int = 16
    pinch_threshold: float = 0.12
    hold_frames: int = 18
    double_tap_frames: int = 14
    click_max_frames: int = 8
    drag_threshold: float = 0.04
    z_scale: float = 1.0
    two_hand_window_frames: int = 12
    zoom_threshold: float = 0.03
    rotate_threshold: float = 0.12
    pan_threshold: float = 0.04


@dataclass(frozen=True)
class FrameInteractionLabels:
    """Frame-level pseudo-labels for both hands and the fused two-hand interaction."""

    sequence_id: str
    timestamp_ns: int
    frame_index: int
    left_label: str = NONE_LABEL
    left_value: float = 0.0
    right_label: str = NONE_LABEL
    right_value: float = 0.0
    two_hand_label: str = NONE_LABEL
    two_hand_value: float = 0.0

    def to_record(self) -> dict[str, int | float | str]:
        """Return a JSON/CSV-serializable record."""
        return {
            "sequence_id": self.sequence_id,
            "timestamp_ns": self.timestamp_ns,
            "frame_index": self.frame_index,
            "left_label": self.left_label,
            "left_value": self.left_value,
            "right_label": self.right_label,
            "right_value": self.right_value,
            "two_hand_label": self.two_hand_label,
            "two_hand_value": self.two_hand_value,
        }


class Hot3dInteractionLabeler:
    """Stateful sequence labeler that resets detectors at sequence boundaries."""

    def __init__(self, config: InteractionLabelerConfig | None = None) -> None:
        self._config = config or InteractionLabelerConfig()

    def label_frames(self, frames: Iterable[InteractionFrame]) -> list[FrameInteractionLabels]:
        """Label ordered frames and reset detector state whenever ``sequence_id`` changes."""
        return list(self.iter_label_frames(frames))

    def iter_label_frames(
        self,
        frames: Iterable[InteractionFrame],
    ) -> Iterable[FrameInteractionLabels]:
        """Stream labels for ordered frames, resetting detector state at sequence boundaries."""
        active_sequence_id: str | None = None
        single_detectors: dict[str, SingleHandInteractionDetector] = {}
        two_hand_controller: TwoHandInteractionController | None = None

        for frame in frames:
            if frame.sequence_id != active_sequence_id:
                active_sequence_id = frame.sequence_id
                single_detectors = {
                    HAND_LEFT: self._make_single_detector(),
                    HAND_RIGHT: self._make_single_detector(),
                }
                two_hand_controller = self._make_two_hand_controller()

            assert two_hand_controller is not None
            left_name, left_value, left_state = self._label_single_hand(
                frame, HAND_LEFT, single_detectors[HAND_LEFT]
            )
            right_name, right_value, right_state = self._label_single_hand(
                frame, HAND_RIGHT, single_detectors[HAND_RIGHT]
            )
            two_hand_controller.update(
                left=left_state,
                right=right_state,
                frame_size=frame.frame_size,
            )
            two_name, two_value = two_hand_controller.detect()
            yield FrameInteractionLabels(
                sequence_id=frame.sequence_id,
                timestamp_ns=frame.timestamp_ns,
                frame_index=frame.frame_index,
                left_label=left_name,
                left_value=float(left_value),
                right_label=right_name,
                right_value=float(right_value),
                two_hand_label=two_name,
                two_hand_value=float(two_value),
            )

    def _make_single_detector(self) -> SingleHandInteractionDetector:
        cfg = self._config
        return SingleHandInteractionDetector(
            window_frames=cfg.single_window_frames,
            pinch_threshold=cfg.pinch_threshold,
            hold_frames=cfg.hold_frames,
            double_tap_frames=cfg.double_tap_frames,
            click_max_frames=cfg.click_max_frames,
            drag_threshold=cfg.drag_threshold,
            z_scale=cfg.z_scale,
        )

    def _make_two_hand_controller(self) -> TwoHandInteractionController:
        cfg = self._config
        return TwoHandInteractionController(
            window_frames=cfg.two_hand_window_frames,
            zoom_threshold=cfg.zoom_threshold,
            rotate_threshold=cfg.rotate_threshold,
            pan_threshold=cfg.pan_threshold,
        )

    @staticmethod
    def _label_single_hand(
        frame: InteractionFrame,
        handedness: str,
        detector: SingleHandInteractionDetector,
    ) -> tuple[str, float, tuple[tuple[float, float], bool] | None]:
        observation = frame.hands.get(handedness)
        if observation is None:
            detector.reset()
            return NONE_LABEL, 0.0, None

        detector.add_frame(
            observation.keypoints_xy,
            observation.pinch_point_frame,
            frame.frame_size,
            observation.keypoints_z,
        )
        name, value = detector.detect()
        return name, float(value), (observation.pinch_point_frame, detector.is_pinching)


def label_interaction_frames(
    frames: Iterable[InteractionFrame],
    config: InteractionLabelerConfig | None = None,
) -> list[FrameInteractionLabels]:
    """Convenience wrapper for :class:`Hot3dInteractionLabeler`."""
    return Hot3dInteractionLabeler(config=config).label_frames(frames)


def write_label_jsonl(labels: Iterable[FrameInteractionLabels], output_path: Path | str) -> int:
    """Write frame labels to JSON Lines and return the number of rows written."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for label in labels:
            handle.write(json.dumps(label.to_record(), sort_keys=True) + "\n")
            count += 1
    return count


def write_label_csv(labels: Iterable[FrameInteractionLabels], output_path: Path | str) -> int:
    """Write frame labels to CSV and return the number of rows written."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for label in labels:
            writer.writerow(label.to_record())
            count += 1
    return count


def load_interaction_frame_jsonl(input_path: Path | str) -> list[InteractionFrame]:
    """Load an intermediate JSONL frame-geometry file into :class:`InteractionFrame` objects."""
    frames: list[InteractionFrame] = []
    with Path(input_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
                frames.append(_frame_from_record(record))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid frame JSONL record at line {line_number}") from exc
    return frames


def iter_hot3d_interaction_frames(
    sequence_dirs: Iterable[Path | str],
    *,
    stream_id: str = ARIA_RGB_STREAM_ID,
    prefer_umetrack: bool = True,
    hot3d_repo_root: Path | str | None = None,
    frame_stride: int = 1,
    include_depth: bool = True,
    min_visible_keypoints: int = MIN_VISIBLE_KEYPOINTS_DEFAULT,
    max_frames: int | None = None,
) -> Iterable[InteractionFrame]:
    """Yield two-hand interaction geometry directly from HOT3D VRS sequence directories.

    This is the real-data bridge. It imports ``projectaria_tools`` and the HOT3D reader stack only
    when called, then extracts both left and right hand poses for each timestamp. Frames without a
    usable projected thumb/index pair are skipped for that hand.
    """
    from src.data.hot3d_dataset import Hot3dHandPoseDataset

    dataset = Hot3dHandPoseDataset(
        sequence_dirs=list(sequence_dirs),
        stream_id=stream_id,
        prefer_umetrack=prefer_umetrack,
        hot3d_repo_root=hot3d_repo_root,
        frame_stride=frame_stride,
    )
    dataset._ensure_providers()

    from data_loaders.loader_hand_poses import Handedness  # type: ignore[import-not-found]
    from projectaria_tools.core.sensor_data import (
        TimeDomain,
        TimeQueryOptions,
    )

    yielded = 0
    handedness_pairs = ((Handedness.Left, HAND_LEFT), (Handedness.Right, HAND_RIGHT))
    for sequence_index, provider in enumerate(dataset._providers):
        sequence_id = dataset._sequence_dirs[sequence_index].name
        hand_provider = dataset._hand_provider(provider)
        timestamps = dataset._frame_timestamps(provider)
        frame_size = _frame_size_for_sequence(dataset, provider, timestamps)
        if frame_size is None:
            logger.debug(
                "skipping %s: no readable stream image for frame-size inference",
                sequence_id,
            )
            continue
        for frame_index, timestamp_ns in enumerate(timestamps):
            if max_frames is not None and yielded >= max_frames:
                return
            try:
                pose_with_dt = hand_provider.get_pose_at_timestamp(
                    timestamp_ns=timestamp_ns,
                    time_query_options=TimeQueryOptions.CLOSEST,
                    time_domain=TimeDomain.TIME_CODE,
                )
            except RuntimeError as exc:
                logger.debug("skipping %s/%s: %s", sequence_id, timestamp_ns, exc)
                continue
            if pose_with_dt is None:
                continue

            hands: dict[str, HandObservation] = {}
            poses = pose_with_dt.pose3d_collection.poses
            for handedness_enum, hand_name in handedness_pairs:
                hand_pose = poses.get(handedness_enum)
                if hand_pose is None:
                    continue
                observation = _observation_from_hot3d_pose(
                    dataset=dataset,
                    provider=provider,
                    hand_provider=hand_provider,
                    hand_pose=hand_pose,
                    timestamp_ns=timestamp_ns,
                    frame_size=frame_size,
                    include_depth=include_depth,
                    min_visible_keypoints=min_visible_keypoints,
                )
                if observation is not None:
                    hands[hand_name] = observation
            yield InteractionFrame(
                sequence_id=sequence_id,
                timestamp_ns=int(timestamp_ns),
                frame_index=int(frame_index),
                frame_size=frame_size,
                hands=hands,
            )
            yielded += 1


def _frame_size_for_sequence(
    dataset: Any,
    provider: object,
    timestamps: Iterable[int],
) -> tuple[int, int] | None:
    """Infer full-frame ``(width, height)`` once per sequence instead of decoding every frame."""
    for timestamp_ns in timestamps:
        try:
            image = dataset._stream_image(provider, timestamp_ns)
        except RuntimeError:
            continue
        return int(image.shape[1]), int(image.shape[0])
    return None


def _frame_from_record(record: Mapping[str, Any]) -> InteractionFrame:
    hands: dict[str, HandObservation] = {}
    raw_hands = record.get("hands", {})
    if not isinstance(raw_hands, Mapping):
        raise ValueError("hands must be a mapping")
    for hand_name in HAND_NAMES:
        raw_hand = raw_hands.get(hand_name) or raw_hands.get(hand_name.lower())
        if raw_hand is None:
            continue
        if not isinstance(raw_hand, Mapping):
            raise ValueError(f"{hand_name} hand must be a mapping")
        visible_keypoints_raw = raw_hand.get("visible_keypoints")
        hands[hand_name] = HandObservation(
            keypoints_xy=np.asarray(raw_hand["keypoints_xy"], dtype=np.float64),
            pinch_point_frame=_pair_float(raw_hand["pinch_point_frame"]),
            keypoints_z=(
                np.asarray(raw_hand["keypoints_z"], dtype=np.float64)
                if raw_hand.get("keypoints_z") is not None
                else None
            ),
            visible_keypoints=(
                int(visible_keypoints_raw) if visible_keypoints_raw is not None else None
            ),
        )
    return InteractionFrame(
        sequence_id=str(record["sequence_id"]),
        timestamp_ns=int(record["timestamp_ns"]),
        frame_index=int(record["frame_index"]),
        frame_size=_pair_int(record["frame_size"]),
        hands=hands,
    )


def _pair_float(value: object) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"expected a 2-item point, got {value!r}")
    return float(value[0]), float(value[1])


def _pair_int(value: object) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"expected a 2-item size, got {value!r}")
    return int(value[0]), int(value[1])


def _observation_from_hot3d_pose(
    *,
    dataset: Any,
    provider: object,
    hand_provider: object,
    hand_pose: object,
    timestamp_ns: int,
    frame_size: tuple[int, int],
    include_depth: bool,
    min_visible_keypoints: int,
) -> HandObservation | None:
    landmarks_world = hand_provider.get_hand_landmarks(hand_pose)  # type: ignore[attr-defined]
    if landmarks_world is None:
        return None
    landmarks_world_np = landmarks_world.detach().cpu().numpy().astype(np.float64)
    try:
        pixels_xy = dataset._project_landmarks(provider, timestamp_ns, landmarks_world_np)
    except RuntimeError as exc:
        logger.debug("could not project hand landmarks at %s: %s", timestamp_ns, exc)
        return None

    remap = np.asarray(dataset._remap_for(hand_provider), dtype=np.int64)
    canonical_pixels = pixels_xy[remap]
    visible = np.isfinite(canonical_pixels).all(axis=1)
    if int(visible.sum()) < min_visible_keypoints:
        return None
    if not visible[THUMB_TIP_INDEX] or not visible[INDEX_TIP_INDEX]:
        return None

    visible_pixels = canonical_pixels[visible]
    x_min = float(np.min(visible_pixels[:, 0]))
    y_min = float(np.min(visible_pixels[:, 1]))
    x_max = float(np.max(visible_pixels[:, 0]))
    y_max = float(np.max(visible_pixels[:, 1]))
    crop_left, crop_top, crop_right, crop_bottom = square_and_pad(
        (x_min, y_min, x_max, y_max),
        image_width=frame_size[0],
        image_height=frame_size[1],
    )
    crop_width = crop_right - crop_left
    crop_height = crop_bottom - crop_top
    if crop_width <= 0 or crop_height <= 0:
        return None

    normalized_x = (canonical_pixels[:, 0] - crop_left) / float(crop_width)
    normalized_y = (canonical_pixels[:, 1] - crop_top) / float(crop_height)
    keypoints_xy = np.stack([normalized_x, normalized_y], axis=1)
    keypoints_xy = np.nan_to_num(keypoints_xy, nan=0.0, posinf=0.0, neginf=0.0)

    # Full-frame pixel keypoints are the inverse of the crop normalization above: they ARE the
    # projected canonical pixels (invisible joints collapse to 0, matching the absent-hand zeros
    # convention in TWO_HAND_FEATURE_DIM). Thumb/index tips are guaranteed visible by the gate.
    keypoints_frame = np.nan_to_num(canonical_pixels, nan=0.0, posinf=0.0, neginf=0.0)

    thumb_point = canonical_pixels[THUMB_TIP_INDEX]
    index_point = canonical_pixels[INDEX_TIP_INDEX]
    pinch_point = (thumb_point + index_point) / 2.0

    keypoints_z = None
    if include_depth:
        world_canonical = landmarks_world_np[remap]
        keypoints_z = world_canonical[:, 2] - world_canonical[WRIST_INDEX, 2]
        keypoints_z = np.nan_to_num(keypoints_z, nan=0.0, posinf=0.0, neginf=0.0)

    return HandObservation(
        keypoints_xy=keypoints_xy,
        pinch_point_frame=(float(pinch_point[0]), float(pinch_point[1])),
        keypoints_z=keypoints_z,
        visible_keypoints=int(visible.sum()),
        keypoints_frame=keypoints_frame,
    )
