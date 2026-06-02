"""Tests for offline HOT3D Apple-Vision-Pro-style interaction auto-labeling."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.contracts import NUM_KEYPOINTS  # noqa: E402
from src.data.hot3d_interaction_labels import (  # noqa: E402
    HAND_LEFT,
    HAND_RIGHT,
    HandObservation,
    InteractionFrame,
    InteractionLabelerConfig,
    label_interaction_frames,
)
from src.interaction.pinch_detector import INDEX_TIP_INDEX, THUMB_TIP_INDEX  # noqa: E402

FRAME_SIZE = (1920, 1080)
CENTRE = 0.5
PINCH_OPEN_GAP = 0.30
PINCH_CLOSED_GAP = 0.04


def _keypoints(*, pinch_gap: float) -> np.ndarray:
    keypoints = np.full((NUM_KEYPOINTS, 2), CENTRE, dtype=np.float64)
    half = pinch_gap / 2.0
    keypoints[THUMB_TIP_INDEX] = (CENTRE - half, CENTRE)
    keypoints[INDEX_TIP_INDEX] = (CENTRE + half, CENTRE)
    return keypoints


def _observation(
    *,
    pinch_gap: float = PINCH_CLOSED_GAP,
    pinch_point: tuple[float, float] = (960.0, 540.0),
) -> HandObservation:
    return HandObservation(
        keypoints_xy=_keypoints(pinch_gap=pinch_gap),
        pinch_point_frame=pinch_point,
    )


def _frame(
    sequence_id: str,
    frame_index: int,
    *,
    left: HandObservation | None = None,
    right: HandObservation | None = None,
) -> InteractionFrame:
    hands = {}
    if left is not None:
        hands[HAND_LEFT] = left
    if right is not None:
        hands[HAND_RIGHT] = right
    return InteractionFrame(
        sequence_id=sequence_id,
        timestamp_ns=1_000_000_000 + frame_index,
        frame_index=frame_index,
        frame_size=FRAME_SIZE,
        hands=hands,
    )


def _config() -> InteractionLabelerConfig:
    return InteractionLabelerConfig(
        single_window_frames=4,
        pinch_threshold=0.12,
        hold_frames=3,
        double_tap_frames=3,
        click_max_frames=2,
        drag_threshold=0.04,
        two_hand_window_frames=4,
        zoom_threshold=0.03,
        rotate_threshold=0.12,
        pan_threshold=0.04,
    )


def test_labeler_emits_tap_on_quick_pinch_release_and_resets_between_sequences() -> None:
    frames = [
        _frame("seq-a", 0, right=_observation(pinch_gap=PINCH_OPEN_GAP)),
        _frame("seq-a", 1, right=_observation(pinch_gap=PINCH_CLOSED_GAP)),
        _frame("seq-a", 2, right=_observation(pinch_gap=PINCH_OPEN_GAP)),
        # A new sequence must not inherit tap state from seq-a.
        _frame("seq-b", 0, right=_observation(pinch_gap=PINCH_OPEN_GAP)),
    ]

    labels = label_interaction_frames(frames, config=_config())

    assert [label.right_label for label in labels] == ["none", "none", "tap", "none"]
    assert all(label.left_label == "none" for label in labels)
    assert all(label.two_hand_label == "none" for label in labels)


def test_labeler_detects_drag_from_full_frame_pinch_point_motion() -> None:
    points = [(100.0, 540.0), (180.0, 540.0), (260.0, 540.0), (360.0, 540.0)]
    frames = [
        _frame("seq-a", index, right=_observation(pinch_point=point))
        for index, point in enumerate(points)
    ]

    labels = label_interaction_frames(frames, config=_config())

    assert labels[-1].right_label == "drag"
    assert labels[-1].right_value > 0.04


def test_labeler_emits_two_hand_zoom_in_when_both_pinching_hands_separate() -> None:
    cx, cy = FRAME_SIZE[0] / 2.0, FRAME_SIZE[1] / 2.0
    spreads = [50.0, 150.0, 250.0, 360.0]
    frames = [
        _frame(
            "seq-a",
            index,
            left=_observation(pinch_point=(cx - spread, cy)),
            right=_observation(pinch_point=(cx + spread, cy)),
        )
        for index, spread in enumerate(spreads)
    ]

    labels = label_interaction_frames(frames, config=_config())

    assert labels[-1].two_hand_label == "two_hand_zoom_in"
    assert labels[-1].two_hand_value > 0.03
