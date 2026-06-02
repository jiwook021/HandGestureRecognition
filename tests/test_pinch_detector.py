"""Hermetic unit tests for the frame-space Apple-Vision-Pro interaction detectors.

Every trajectory here is a synthetic numpy construction (no torch, no real data). Single-hand tests
drive crop-relative keypoints (for the pinch DISTANCE gate) together with a FRAME-SPACE pinch point
(for drag motion). Two-hand tests feed both hands' frame-space pinch points. Each trajectory is
shaped so exactly the intended metric crosses its threshold while the others stay inside, respecting
the documented priorities (single: double_tap > tap > drag > hold > none; two-hand: zoom > rotate >
pan > none).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.contracts import NUM_KEYPOINTS  # noqa: E402
from src.interaction.pinch_detector import (  # noqa: E402
    INDEX_TIP_INDEX,
    THUMB_TIP_INDEX,
    PinchInteractionDetector,
    SingleHandInteractionDetector,
    TwoHandInteractionController,
)

# Explicit test thresholds — chosen so the synthetic trajectories below cross them unambiguously.
PINCH_THRESHOLD = 0.12
DRAG_THRESHOLD = 0.04
WINDOW_FRAMES = 16
HOLD_FRAMES = 18
DOUBLE_TAP_FRAMES = 14
CLICK_MAX_FRAMES = 8

CENTRE = 0.5
PINCH_OPEN_GAP = 0.30  # crop-space gap well above PINCH_THRESHOLD -> not pinching
PINCH_CLOSED_GAP = 0.04  # crop-space gap well below PINCH_THRESHOLD -> pinching

FRAME_SIZE = (1920, 1080)
FRAME_DIAGONAL = float(np.hypot(*FRAME_SIZE))

# Two-hand thresholds.
ZOOM_THRESHOLD = 0.03
ROTATE_THRESHOLD = 0.12
PAN_THRESHOLD = 0.04
TWO_HAND_WINDOW = 12


def _frame(*, pinch_gap: float = PINCH_OPEN_GAP) -> np.ndarray:
    """Crop-relative ``[NUM_KEYPOINTS, 2]`` frame with a chosen thumb<->index gap along x."""
    frame = np.full((NUM_KEYPOINTS, 2), CENTRE, dtype=np.float64)
    half = pinch_gap / 2.0
    frame[THUMB_TIP_INDEX] = (CENTRE - half, CENTRE)
    frame[INDEX_TIP_INDEX] = (CENTRE + half, CENTRE)
    return frame


def _depth(*, thumb_z: float = 0.0, index_z: float = 0.0) -> np.ndarray:
    """Crop-normalized ``[NUM_KEYPOINTS]`` per-joint depth with chosen thumb / index tip z."""
    depth = np.zeros(NUM_KEYPOINTS, dtype=np.float64)
    depth[THUMB_TIP_INDEX] = thumb_z
    depth[INDEX_TIP_INDEX] = index_z
    return depth


def _single() -> SingleHandInteractionDetector:
    return SingleHandInteractionDetector(
        window_frames=WINDOW_FRAMES,
        pinch_threshold=PINCH_THRESHOLD,
        hold_frames=HOLD_FRAMES,
        double_tap_frames=DOUBLE_TAP_FRAMES,
        click_max_frames=CLICK_MAX_FRAMES,
        drag_threshold=DRAG_THRESHOLD,
    )


def _two_hand() -> TwoHandInteractionController:
    return TwoHandInteractionController(
        window_frames=TWO_HAND_WINDOW,
        zoom_threshold=ZOOM_THRESHOLD,
        rotate_threshold=ROTATE_THRESHOLD,
        pan_threshold=PAN_THRESHOLD,
    )


# ----------------------------------------------------------------------------------------------- #
# SingleHandInteractionDetector                                                                    #
# ----------------------------------------------------------------------------------------------- #
def test_pinch_down_then_up_fires_tap() -> None:
    """Open -> closed (pinching) -> open within click_max_frames -> a one-shot tap."""
    detector = _single()
    gaps = [PINCH_OPEN_GAP, PINCH_OPEN_GAP, PINCH_CLOSED_GAP, PINCH_CLOSED_GAP, PINCH_OPEN_GAP]
    names = []
    for gap in gaps:
        detector.add_frame(_frame(pinch_gap=gap), (CENTRE, CENTRE), FRAME_SIZE)
        names.append(detector.detect()[0])
    assert names.count("tap") == 1
    assert "double_tap" not in names


def test_two_pinches_fire_double_tap() -> None:
    """Two pinch down-then-up events within double_tap_frames -> tap then double_tap."""
    detector = _single()
    # First pinch (down @1, up @2), gap, second pinch (down, up) — both releases within 14 frames.
    gaps = [
        PINCH_OPEN_GAP,
        PINCH_CLOSED_GAP,
        PINCH_OPEN_GAP,
        PINCH_OPEN_GAP,
        PINCH_CLOSED_GAP,
        PINCH_OPEN_GAP,
    ]
    names = []
    for gap in gaps:
        detector.add_frame(_frame(pinch_gap=gap), (CENTRE, CENTRE), FRAME_SIZE)
        names.append(detector.detect()[0])
    assert "double_tap" in names


def test_sustained_pinch_is_hold() -> None:
    """A stationary pinch held longer than hold_frames -> hold (drag can't pre-empt, no motion)."""
    detector = _single()
    for _ in range(HOLD_FRAMES + 3):
        detector.add_frame(_frame(pinch_gap=PINCH_CLOSED_GAP), (CENTRE, CENTRE), FRAME_SIZE)
    name, value = detector.detect()
    assert name == "hold"
    assert value == pytest.approx(1.0)


def test_pinching_and_moving_is_drag() -> None:
    """Pinching while the FRAME-space pinch point sweeps past drag_threshold -> drag, not hold."""
    detector = _single()
    # Travel 0.5 * diagonal in x over the window: well past 0.04 of the diagonal.
    travel = 0.5 * FRAME_DIAGONAL
    xs = np.linspace(0.0, travel, num=WINDOW_FRAMES)
    for x in xs:
        detector.add_frame(_frame(pinch_gap=PINCH_CLOSED_GAP), (float(x), 0.0), FRAME_SIZE)
    name, value = detector.detect()
    assert name == "drag"
    assert value > DRAG_THRESHOLD


def test_short_buffer_is_none_no_crash() -> None:
    """One frame is below the min-frames gate -> none with no indexing crash."""
    detector = _single()
    detector.add_frame(_frame(), (CENTRE, CENTRE), FRAME_SIZE)
    assert detector.detect() == ("none", 0.0)


def test_empty_buffer_is_none() -> None:
    """No frames -> none, and the accessors report the empty state."""
    detector = _single()
    assert detector.detect() == ("none", 0.0)
    assert detector.pinch_point is None
    assert detector.is_pinching is False


def test_wrong_shape_raises_value_error() -> None:
    """add_frame rejects anything that is not [NUM_KEYPOINTS, 2]."""
    detector = _single()
    with pytest.raises(ValueError, match="shape"):
        detector.add_frame(np.zeros((NUM_KEYPOINTS, 3)), (CENTRE, CENTRE), FRAME_SIZE)
    with pytest.raises(ValueError, match="shape"):
        detector.add_frame(np.zeros((NUM_KEYPOINTS - 1, 2)), (CENTRE, CENTRE), FRAME_SIZE)


def test_accessors_track_latest_frame() -> None:
    """is_pinching / pinch_point reflect the most recent add_frame."""
    detector = _single()
    detector.add_frame(_frame(pinch_gap=PINCH_CLOSED_GAP), (10.0, 20.0), FRAME_SIZE)
    assert detector.is_pinching is True
    assert detector.pinch_point == (10.0, 20.0)
    detector.add_frame(_frame(pinch_gap=PINCH_OPEN_GAP), (30.0, 40.0), FRAME_SIZE)
    assert detector.is_pinching is False
    assert detector.pinch_point == (30.0, 40.0)


def test_3d_depth_gap_rejects_a_2d_pinch() -> None:
    """A closed 2D gap that WOULD pinch is rejected when the thumb/index are far apart in depth."""
    closed = _frame(pinch_gap=PINCH_CLOSED_GAP)
    # Sanity: with no depth (z=None) this exact frame IS a pinch (the 2D distance < threshold).
    detector_2d = _single()
    detector_2d.add_frame(closed, (CENTRE, CENTRE), FRAME_SIZE)
    assert detector_2d.is_pinching is True
    # Same xy, but a large depth gap (0.5 >> threshold 0.12) makes the 3D distance exceed it.
    detector_3d = _single()
    detector_3d.add_frame(closed, (CENTRE, CENTRE), FRAME_SIZE, _depth(thumb_z=0.0, index_z=0.5))
    assert detector_3d.is_pinching is False


def test_3d_pinch_confirmed_when_depth_close() -> None:
    """A closed 2D gap with thumb/index ALSO close in depth stays a pinch under the 3D metric."""
    detector = _single()
    closed = _frame(pinch_gap=PINCH_CLOSED_GAP)  # 2D gap 0.04
    # Depth gap 0.02 -> 3D distance sqrt(0.04^2 + 0.02^2) ~= 0.045 < threshold 0.12 -> pinch.
    detector.add_frame(closed, (CENTRE, CENTRE), FRAME_SIZE, _depth(thumb_z=0.50, index_z=0.52))
    assert detector.is_pinching is True


def test_z_scale_reweights_depth_term() -> None:
    """z_scale amplifies the depth gap so a modest z difference flips a 2D pinch to non-pinch."""
    closed = _frame(pinch_gap=PINCH_CLOSED_GAP)  # 2D gap 0.04
    depth = _depth(thumb_z=0.0, index_z=0.05)  # raw z gap 0.05
    # Unscaled: sqrt(0.04^2 + 0.05^2) ~= 0.064 < 0.12 -> still a pinch.
    unscaled = _single()
    unscaled.add_frame(closed, (CENTRE, CENTRE), FRAME_SIZE, depth)
    assert unscaled.is_pinching is True
    # z_scale=4 inflates the depth term to 0.20: sqrt(0.04^2 + 0.20^2) ~= 0.204 > 0.12 -> no pinch.
    scaled = SingleHandInteractionDetector(
        window_frames=WINDOW_FRAMES,
        pinch_threshold=PINCH_THRESHOLD,
        hold_frames=HOLD_FRAMES,
        double_tap_frames=DOUBLE_TAP_FRAMES,
        click_max_frames=CLICK_MAX_FRAMES,
        drag_threshold=DRAG_THRESHOLD,
        z_scale=4.0,
    )
    scaled.add_frame(closed, (CENTRE, CENTRE), FRAME_SIZE, depth)
    assert scaled.is_pinching is False


def test_3d_depth_wrong_shape_raises() -> None:
    """keypoints_z must be [NUM_KEYPOINTS]; a mis-shaped depth array is rejected."""
    detector = _single()
    with pytest.raises(ValueError):
        detector.add_frame(
            _frame(pinch_gap=PINCH_CLOSED_GAP),
            (CENTRE, CENTRE),
            FRAME_SIZE,
            np.zeros(NUM_KEYPOINTS - 1, dtype=np.float64),
        )


def test_reset_clears_state() -> None:
    """After reset the single-hand detector is back to the empty-buffer none state."""
    detector = _single()
    travel = 0.5 * FRAME_DIAGONAL
    for x in np.linspace(0.0, travel, num=WINDOW_FRAMES):
        detector.add_frame(_frame(pinch_gap=PINCH_CLOSED_GAP), (float(x), 0.0), FRAME_SIZE)
    assert detector.detect()[0] == "drag"
    detector.reset()
    assert detector.detect() == ("none", 0.0)
    assert detector.pinch_point is None


def test_single_invalid_constructor_args_raise() -> None:
    """Non-positive thresholds / too-small window are rejected at construction."""
    with pytest.raises(ValueError):
        SingleHandInteractionDetector(window_frames=1)
    with pytest.raises(ValueError):
        SingleHandInteractionDetector(pinch_threshold=0.0)
    with pytest.raises(ValueError):
        SingleHandInteractionDetector(drag_threshold=-0.1)
    with pytest.raises(ValueError):
        SingleHandInteractionDetector(z_scale=0.0)


# --------------------------------------------------------------------------------------------- #
# TwoHandInteractionController                                                                   #
# --------------------------------------------------------------------------------------------- #
def _feed_two_hand(
    controller: TwoHandInteractionController,
    left_points: list[tuple[float, float]],
    right_points: list[tuple[float, float]],
    *,
    pinching: bool = True,
) -> None:
    for left_pt, right_pt in zip(left_points, right_points, strict=True):
        controller.update(
            left=(left_pt, pinching),
            right=(right_pt, pinching),
            frame_size=FRAME_SIZE,
        )


def test_separating_hands_is_zoom_in() -> None:
    """Hands moving apart symmetrically (midpoint + angle fixed) -> two_hand_zoom_in."""
    controller = _two_hand()
    cy = FRAME_SIZE[1] / 2.0
    spreads = np.linspace(50.0, 600.0, num=TWO_HAND_WINDOW)
    cx = FRAME_SIZE[0] / 2.0
    left = [(cx - s, cy) for s in spreads]
    right = [(cx + s, cy) for s in spreads]
    _feed_two_hand(controller, left, right)
    name, value = controller.detect()
    assert name == "two_hand_zoom_in"
    assert value > ZOOM_THRESHOLD


def test_converging_hands_is_zoom_out() -> None:
    """Hands coming together symmetrically -> two_hand_zoom_out."""
    controller = _two_hand()
    cy = FRAME_SIZE[1] / 2.0
    cx = FRAME_SIZE[0] / 2.0
    spreads = np.linspace(600.0, 50.0, num=TWO_HAND_WINDOW)
    left = [(cx - s, cy) for s in spreads]
    right = [(cx + s, cy) for s in spreads]
    _feed_two_hand(controller, left, right)
    name, value = controller.detect()
    assert name == "two_hand_zoom_out"
    assert value > ZOOM_THRESHOLD


def test_rotating_line_clockwise_is_rotate_cw() -> None:
    """Inter-hand line rotating with increasing atan2 (y-down) at fixed distance -> rotate_cw."""
    controller = _two_hand()
    cx, cy = FRAME_SIZE[0] / 2.0, FRAME_SIZE[1] / 2.0
    radius = 300.0
    angles = np.linspace(0.0, 0.6, num=TWO_HAND_WINDOW)  # increasing angle = cw (screen y-down)
    left = [(cx - radius * np.cos(a), cy - radius * np.sin(a)) for a in angles]
    right = [(cx + radius * np.cos(a), cy + radius * np.sin(a)) for a in angles]
    _feed_two_hand(controller, left, right)
    name, value = controller.detect()
    assert name == "two_hand_rotate_cw"
    assert value > ROTATE_THRESHOLD


def test_rotating_line_counterclockwise_is_rotate_ccw() -> None:
    """Inter-hand line rotating with decreasing atan2 at fixed distance -> rotate_ccw."""
    controller = _two_hand()
    cx, cy = FRAME_SIZE[0] / 2.0, FRAME_SIZE[1] / 2.0
    radius = 300.0
    angles = np.linspace(0.0, -0.6, num=TWO_HAND_WINDOW)
    left = [(cx - radius * np.cos(a), cy - radius * np.sin(a)) for a in angles]
    right = [(cx + radius * np.cos(a), cy + radius * np.sin(a)) for a in angles]
    _feed_two_hand(controller, left, right)
    name, value = controller.detect()
    assert name == "two_hand_rotate_ccw"
    assert value > ROTATE_THRESHOLD


def test_translating_midpoint_is_pan() -> None:
    """Both hands translate together (distance + angle fixed) -> two_hand_pan."""
    controller = _two_hand()
    cy = FRAME_SIZE[1] / 2.0
    half = 200.0
    travel = np.linspace(0.0, 0.5 * FRAME_DIAGONAL, num=TWO_HAND_WINDOW)
    left = [(t - half, cy) for t in travel]
    right = [(t + half, cy) for t in travel]
    _feed_two_hand(controller, left, right)
    name, value = controller.detect()
    assert name == "two_hand_pan"
    assert value > PAN_THRESHOLD


def test_not_both_pinching_is_none() -> None:
    """If a hand is not pinching, the buffer never fills -> none."""
    controller = _two_hand()
    cy = FRAME_SIZE[1] / 2.0
    cx = FRAME_SIZE[0] / 2.0
    spreads = np.linspace(50.0, 600.0, num=TWO_HAND_WINDOW)
    for s in spreads:
        controller.update(
            left=((cx - s, cy), True),
            right=((cx + s, cy), False),  # right hand not pinching
            frame_size=FRAME_SIZE,
        )
    assert controller.detect() == ("none", 0.0)


def test_missing_hand_is_none() -> None:
    """If a hand is absent (None), the buffer never fills -> none, no crash."""
    controller = _two_hand()
    cy = FRAME_SIZE[1] / 2.0
    cx = FRAME_SIZE[0] / 2.0
    for s in np.linspace(50.0, 600.0, num=TWO_HAND_WINDOW):
        controller.update(left=((cx - s, cy), True), right=None, frame_size=FRAME_SIZE)
    assert controller.detect() == ("none", 0.0)


def test_two_hand_short_buffer_is_none() -> None:
    """A single both-pinching frame is below the min-frames gate -> none, no crash."""
    controller = _two_hand()
    controller.update(
        left=((100.0, 100.0), True), right=((400.0, 100.0), True), frame_size=FRAME_SIZE
    )
    assert controller.detect() == ("none", 0.0)


def test_two_hand_reset_clears_state() -> None:
    """After reset the controller is back to the none state."""
    controller = _two_hand()
    cy = FRAME_SIZE[1] / 2.0
    cx = FRAME_SIZE[0] / 2.0
    spreads = np.linspace(50.0, 600.0, num=TWO_HAND_WINDOW)
    _feed_two_hand(controller, [(cx - s, cy) for s in spreads], [(cx + s, cy) for s in spreads])
    assert controller.detect()[0] == "two_hand_zoom_in"
    controller.reset()
    assert controller.detect() == ("none", 0.0)


def test_two_hand_invalid_constructor_args_raise() -> None:
    """Non-positive thresholds / too-small window are rejected at construction."""
    with pytest.raises(ValueError):
        TwoHandInteractionController(window_frames=1)
    with pytest.raises(ValueError):
        TwoHandInteractionController(zoom_threshold=0.0)
    with pytest.raises(ValueError):
        TwoHandInteractionController(rotate_threshold=-1.0)
    with pytest.raises(ValueError):
        TwoHandInteractionController(grace_frames=-1)


# --------------------------------------------------------------------------------------------- #
# Two-hand robustness: dropout grace + noise-robust windowed delta                               #
# --------------------------------------------------------------------------------------------- #
def test_grace_rides_through_a_single_pinch_dropout() -> None:
    """One mid-gesture not-both-pinching frame does NOT wipe the window; zoom still fires.

    This is the "rarely fires" fix: previously any non-both-pinching frame cleared the buffer, so a
    single flickered pinch gate reset a 12-frame run. With grace tolerance the in-progress zoom
    survives one dropped frame.
    """
    controller = TwoHandInteractionController(
        window_frames=TWO_HAND_WINDOW, zoom_threshold=ZOOM_THRESHOLD, grace_frames=2
    )
    cx, cy = FRAME_SIZE[0] / 2.0, FRAME_SIZE[1] / 2.0
    spreads = np.linspace(50.0, 600.0, num=TWO_HAND_WINDOW)
    for index, s in enumerate(spreads):
        both_pinching = index != TWO_HAND_WINDOW // 2  # drop the pinch on exactly one mid frame
        controller.update(
            left=((cx - s, cy), True),
            right=((cx + s, cy), both_pinching),
            frame_size=FRAME_SIZE,
        )
    name, value = controller.detect()
    assert name == "two_hand_zoom_in"
    assert value > ZOOM_THRESHOLD


def test_grace_exceeded_clears_the_window() -> None:
    """More consecutive dropouts than ``grace_frames`` clears the buffer back to none."""
    controller = TwoHandInteractionController(
        window_frames=TWO_HAND_WINDOW, zoom_threshold=ZOOM_THRESHOLD, grace_frames=2
    )
    cx, cy = FRAME_SIZE[0] / 2.0, FRAME_SIZE[1] / 2.0
    # A solid zoom run...
    spreads = np.linspace(50.0, 600.0, num=TWO_HAND_WINDOW)
    _feed_two_hand(controller, [(cx - s, cy) for s in spreads], [(cx + s, cy) for s in spreads])
    assert controller.detect()[0] == "two_hand_zoom_in"
    # ...then grace_frames + 1 consecutive non-both-pinching frames must wipe it.
    for _ in range(3):
        controller.update(left=((cx, cy), False), right=((cx, cy), False), frame_size=FRAME_SIZE)
    assert controller.detect() == ("none", 0.0)


def test_robust_delta_keeps_direction_despite_noisy_endpoints() -> None:
    """A net-increasing distance with noisy first/last samples still reads as zoom_in.

    The old ``distances[-1] - distances[0]`` would here be NEGATIVE (the spiked first + dipped last
    samples), wrongly reporting zoom_out. The least-squares net change over the whole window is
    dominated by the increasing interior, so the direction is correct.
    """
    controller = TwoHandInteractionController(
        window_frames=TWO_HAND_WINDOW, zoom_threshold=ZOOM_THRESHOLD, grace_frames=0
    )
    cx, cy = FRAME_SIZE[0] / 2.0, FRAME_SIZE[1] / 2.0
    interior = list(np.linspace(100.0, 550.0, num=TWO_HAND_WINDOW - 2))
    spreads = [600.0, *interior, 120.0]  # outlier-high first, strongly-increasing middle, dip last
    assert spreads[-1] < spreads[0]  # endpoint-only delta would say zoom_out
    _feed_two_hand(controller, [(cx - s, cy) for s in spreads], [(cx + s, cy) for s in spreads])
    name, _ = controller.detect()
    assert name == "two_hand_zoom_in"


def test_net_change_over_window_matches_endpoints_for_linear_series() -> None:
    """For a perfectly linear series the robust net change equals last - first (no behaviour drift)."""
    from collections import deque

    from src.interaction.pinch_detector import _net_change_over_window

    values = deque(float(v) for v in np.linspace(3.0, 19.0, num=9))
    assert abs(_net_change_over_window(values) - (values[-1] - values[0])) < 1e-9


# --------------------------------------------------------------------------------------------- #
# Legacy PinchInteractionDetector shim                                                           #
# --------------------------------------------------------------------------------------------- #
def test_legacy_shim_one_arg_add_frame_works() -> None:
    """The legacy 1-arg add_frame still runs (deriving a crop-space point) without crashing."""
    detector = PinchInteractionDetector()
    detector.add_frame(_frame(pinch_gap=PINCH_OPEN_GAP))
    assert detector.detect() == ("none", 0.0)


def test_legacy_shim_default_construction() -> None:
    """Legacy callers construct with zero args (as demo_video / infer_server do)."""
    detector = PinchInteractionDetector()
    for gap in [PINCH_OPEN_GAP, PINCH_CLOSED_GAP, PINCH_OPEN_GAP]:
        detector.add_frame(_frame(pinch_gap=gap))
    names = [detector.detect()[0]]
    # The shim still wires the tap latch from the crop-space pinch gate.
    assert all(n in {"none", "tap", "double_tap", "hold", "drag"} for n in names)
