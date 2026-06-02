"""Deterministic, rule-based hand-interaction detectors (Apple-Vision-Pro-style gestures).

This module turns per-hand 2-D keypoint trajectories into a single interaction verb plus a scalar
magnitude. It is intentionally dependency-light (stdlib + numpy only — NEVER torch): it runs inside
the live pose worker right after keypoints are produced, so it must stay pure, allocation-light, and
free of any I/O or model dependency. The emitted verbs are exactly the members of
:data:`src.contracts.INTERACTION_CLASSES`, so the rule detector and the learned interaction model
share one label space.

Why FRAME-SPACE? The hand crop *follows* the hand, so crop-relative keypoints barely move even as
the hand sweeps across the image — making drag/zoom/rotate/pan undetectable from crop coordinates.
The Apple-Vision-Pro interaction set is therefore measured from the pinch point expressed in
FULL-FRAME pixel coordinates. The pinch *distance* (is-pinching gate) stays crop-intrinsic because
it is a finger-relative quantity that is invariant to where the hand sits in the frame.

Geometry conventions:

* Crop space: ``x`` increases to the **right**, ``y`` increases **downward** (image convention),
  normalized ``[0, 1]``. The **pinch metric** is the euclidean THUMB_TIP<->INDEX_FINGER_TIP
  distance; ``is_pinching`` is ``pinch_metric < pinch_threshold``. When a per-joint depth
  ``keypoints_z`` is supplied (the MediaPipe provider carries one), the pinch metric becomes the
  **3D** thumb-index distance ``sqrt(dx^2 + dy^2 + (z_scale * dz)^2)`` so two fingers that are close
  in 2D but separated in depth are correctly rejected as a non-pinch. With ``keypoints_z`` omitted
  the metric stays the original 2D distance, so the behaviour is unchanged for 2D-only providers.
* Frame space: pixel ``(x, y)`` of the thumb-index midpoint in the full frame. Magnitudes derived
  from frame-space motion are normalized by the **frame diagonal** ``sqrt(width^2 + height^2)`` so
  thresholds are resolution-independent fractions.

Sign conventions (documented, since the worker subagent and tests depend on them):

* **zoom**: inter-hand distance INCREASING over the window = ``two_hand_zoom_in``; DECREASING =
  ``two_hand_zoom_out``.
* **rotate**: angle = ``atan2(dy, dx)`` of the right-minus-left inter-hand vector. Screen ``y`` is
  **down**, so an INCREASING ``atan2`` corresponds to a clockwise on-screen turn:
  ``two_hand_rotate_cw`` = positive Δangle, ``two_hand_rotate_ccw`` = negative Δangle.

Single-hand priority (highest first): ``double_tap`` > ``tap`` > ``drag`` > ``hold`` > ``none``.
``double_tap``/``tap`` are discrete one-shot latches (pinch down-then-up transitions) and pre-empt
the continuous ``drag``; ``drag`` (frame-space motion while pinching) pre-empts a static ``hold`` so
a moving sustained pinch reads as a drag rather than a hold.

Two-hand priority (highest first): ``two_hand_zoom_in``/``out`` > ``two_hand_rotate_cw``/``ccw`` >
``two_hand_pan`` > ``none``.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from src.contracts import INTERACTION_CLASSES, KEYPOINT_NAMES, NUM_KEYPOINTS

# --------------------------------------------------------------------------------------------- #
# Keypoint indices (derived from the canonical MediaPipe ordering — never hardcoded inline)     #
# --------------------------------------------------------------------------------------------- #
WRIST_INDEX: int = KEYPOINT_NAMES.index("WRIST")
THUMB_TIP_INDEX: int = KEYPOINT_NAMES.index("THUMB_TIP")
INDEX_TIP_INDEX: int = KEYPOINT_NAMES.index("INDEX_FINGER_TIP")

# --------------------------------------------------------------------------------------------- #
# Interaction verb names (pulled by name so the label strings are never re-typed / mistyped)     #
# --------------------------------------------------------------------------------------------- #
NONE: str = INTERACTION_CLASSES[0]
TAP: str = "tap"
DOUBLE_TAP: str = "double_tap"
HOLD: str = "hold"
DRAG: str = "drag"
TWO_HAND_ZOOM_IN: str = "two_hand_zoom_in"
TWO_HAND_ZOOM_OUT: str = "two_hand_zoom_out"
TWO_HAND_ROTATE_CW: str = "two_hand_rotate_cw"
TWO_HAND_ROTATE_CCW: str = "two_hand_rotate_ccw"
TWO_HAND_PAN: str = "two_hand_pan"

# Sanity: every verb we emit must be a member of the shared label space.
assert {
    NONE,
    TAP,
    DOUBLE_TAP,
    HOLD,
    DRAG,
    TWO_HAND_ZOOM_IN,
    TWO_HAND_ZOOM_OUT,
    TWO_HAND_ROTATE_CW,
    TWO_HAND_ROTATE_CCW,
    TWO_HAND_PAN,
}.issubset(set(INTERACTION_CLASSES))

# Geometry / bookkeeping constants (named so there are no magic numbers in the logic below).
COORD_DIM: int = 2  # (x, y) per keypoint / per point
MIN_FRAMES_FOR_DELTA: int = 2  # need at least two frames to form any net-over-window delta
IDLE_VALUE: float = 0.0
TWO: float = 2.0  # midpoint averaging divisor
MIN_FRAME_DIMENSION: int = 1  # smallest sane frame width/height in pixels

# Two-hand dropout tolerance: how many consecutive frames where the hands are not BOTH pinching
# (a flickered pinch gate, a one-frame tracking dropout) the controller rides through before
# clearing its window. Without this a single bad frame wipes the whole run, so a 12-frame
# both-pinching streak almost never accumulates and zoom/rotate/pan "rarely fire".
DEFAULT_GRACE_FRAMES: int = 3


def _net_change_over_window(values: deque[float]) -> float:
    """Net change of a series over its window via a least-squares line fit: ``slope * (n - 1)``.

    The naive ``values[-1] - values[0]`` is decided by exactly two (possibly noisy) endpoints, so a
    single jittered first/last sample flips both the magnitude AND the sign — the "wrong direction"
    failure mode for zoom/pan. Fitting a line through ALL buffered samples and reporting its net
    rise across the window is noise-robust and sign-stable. For a perfectly linear series this is
    identical to ``values[-1] - values[0]``, so existing monotonic behaviour is unchanged.
    """
    count = len(values)
    if count < MIN_FRAMES_FOR_DELTA:
        return IDLE_VALUE
    y = np.fromiter(values, dtype=np.float64, count=count)
    x = np.arange(count, dtype=np.float64)
    x_centered = x - x.mean()
    denominator = float(np.dot(x_centered, x_centered))
    if denominator == IDLE_VALUE:  # degenerate (shouldn't happen for count >= 2)
        return IDLE_VALUE
    slope = float(np.dot(x_centered, y - y.mean()) / denominator)
    return slope * (count - 1)


def _frame_diagonal(frame_size: tuple[int, int]) -> float:
    """Euclidean diagonal length (in pixels) of a ``(width, height)`` frame.

    Raises:
        ValueError: if either dimension is below :data:`MIN_FRAME_DIMENSION`.
    """
    width, height = frame_size
    if width < MIN_FRAME_DIMENSION or height < MIN_FRAME_DIMENSION:
        raise ValueError(
            f"frame_size dimensions must be >= {MIN_FRAME_DIMENSION}, got {frame_size}"
        )
    return float(np.hypot(float(width), float(height)))


class SingleHandInteractionDetector:
    """Per-hand, frame-space detector for the single-hand Vision-Pro interactions.

    The detector keeps a sliding window of the most recent ``window_frames`` frame-space pinch
    points plus their is-pinching flags, and a small tap/hold state machine driven by a monotonic
    frame counter (so ``hold_frames`` and ``double_tap_frames`` may exceed ``window_frames``).
    Each :meth:`detect` call resolves the current state to one of :data:`INTERACTION_CLASSES`
    together with a scalar magnitude.
    """

    def __init__(
        self,
        *,
        window_frames: int = 16,
        pinch_threshold: float = 0.12,
        hold_frames: int = 18,
        double_tap_frames: int = 14,
        click_max_frames: int = 8,
        drag_threshold: float = 0.04,
        z_scale: float = 1.0,
    ) -> None:
        """Configure the single-hand detector.

        Args:
            window_frames: sliding-window length (retained frame-space pinch points) for drag.
            pinch_threshold: crop-space pinch distance below which the hand is "pinching".
            hold_frames: a pinch held continuously for strictly more than this many frames is a
                ``hold``. Measured from the monotonic frame counter, so it may exceed
                ``window_frames``.
            double_tap_frames: maximum span, in frames, between two consecutive tap-releases
                (up-to-up) for the second to be promoted to ``double_tap``.
            click_max_frames: maximum span, in frames, between a pinch DOWN and the following UP for
                that pair to count as a tap.
            drag_threshold: minimum frame-space pinch-point net displacement over the window,
                as a FRACTION OF THE FRAME DIAGONAL, to register a ``drag`` while pinching.
            z_scale: multiplier applied to the thumb-index depth difference inside the 3D pinch
                metric (see :meth:`add_frame`). A provider's relative ``z`` is not guaranteed to
                share the crop-normalized ``x``/``y`` scale, so this lets the depth term be
                re-weighted; the default ``1.0`` weights depth equally with ``x``/``y``. Ignored
                while ``keypoints_z`` is ``None`` (pure 2D metric).

        Raises:
            ValueError: if any threshold/window/frame-count argument is out of range.
        """
        if window_frames < MIN_FRAMES_FOR_DELTA:
            raise ValueError(
                f"window_frames must be >= {MIN_FRAMES_FOR_DELTA}, got {window_frames}"
            )
        if pinch_threshold <= IDLE_VALUE:
            raise ValueError(f"pinch_threshold must be positive, got {pinch_threshold}")
        if hold_frames < 1:
            raise ValueError(f"hold_frames must be >= 1, got {hold_frames}")
        if double_tap_frames < 1:
            raise ValueError(f"double_tap_frames must be >= 1, got {double_tap_frames}")
        if click_max_frames < 1:
            raise ValueError(f"click_max_frames must be >= 1, got {click_max_frames}")
        if drag_threshold <= IDLE_VALUE:
            raise ValueError(f"drag_threshold must be positive, got {drag_threshold}")
        if z_scale <= IDLE_VALUE:
            raise ValueError(f"z_scale must be positive, got {z_scale}")

        self._window_frames = window_frames
        self._pinch_threshold = pinch_threshold
        self._hold_frames = hold_frames
        self._double_tap_frames = double_tap_frames
        self._click_max_frames = click_max_frames
        self._drag_threshold = drag_threshold
        self._z_scale = z_scale

        self._points: deque[tuple[float, float]] = deque(maxlen=window_frames)
        self._pinching: deque[bool] = deque(maxlen=window_frames)
        self._frame_size: tuple[int, int] | None = None

        self._frame_counter: int = 0
        self._is_pinching: bool = False
        self._pinch_point: tuple[float, float] | None = None
        self._pinch_down_frame: int | None = None
        self._last_tap_frame: int | None = None
        self._tap_pending: bool = False
        self._double_tap_pending: bool = False

    @property
    def is_pinching(self) -> bool:
        """Whether the most recently added frame was a pinch (crop-space distance gate)."""
        return self._is_pinching

    @property
    def pinch_point(self) -> tuple[float, float] | None:
        """The latest frame-space thumb-index midpoint, or ``None`` if no frame has been added."""
        return self._pinch_point

    def reset(self) -> None:
        """Clear the window and the tap/hold state machine back to the empty-buffer state."""
        self._points.clear()
        self._pinching.clear()
        self._frame_size = None
        self._frame_counter = 0
        self._is_pinching = False
        self._pinch_point = None
        self._pinch_down_frame = None
        self._last_tap_frame = None
        self._tap_pending = False
        self._double_tap_pending = False

    def add_frame(
        self,
        keypoints_xy: np.ndarray,
        pinch_point_frame: tuple[float, float],
        frame_size: tuple[int, int],
        keypoints_z: np.ndarray | None = None,
    ) -> None:
        """Append one frame and advance the tap/hold state machine.

        Args:
            keypoints_xy: crop-relative normalized ``[0, 1]`` array of shape ``[NUM_KEYPOINTS, 2]``.
                Used only for the crop-intrinsic pinch DISTANCE / ``is_pinching`` gate.
            pinch_point_frame: thumb-index midpoint in FULL-FRAME pixel ``(x, y)`` — the quantity
                that actually moves when the hand drags across the image.
            frame_size: ``(width, height)`` of the full frame, used to normalize drag magnitude by
                the frame diagonal.
            keypoints_z: optional per-joint relative depth of shape ``[NUM_KEYPOINTS]``, on the same
                crop-normalized scale as ``x``/``y`` where possible (MediaPipe surfaces one).
                When supplied, the pinch metric becomes the 3D thumb-index distance
                ``sqrt(dx^2 + dy^2 + (z_scale * dz)^2)`` so fingers close in 2D but far in depth are
                not a pinch. When ``None`` the metric is the original 2D distance (unchanged).

        Raises:
            ValueError: if ``keypoints_xy`` is not shape ``(NUM_KEYPOINTS, 2)``, ``keypoints_z`` (if
                given) is not shape ``(NUM_KEYPOINTS,)``, or ``frame_size`` is degenerate.
        """
        expected_shape = (NUM_KEYPOINTS, COORD_DIM)
        if keypoints_xy.shape != expected_shape:
            raise ValueError(
                f"keypoints_xy must have shape {expected_shape}, got {keypoints_xy.shape}"
            )
        depth: np.ndarray | None = None
        if keypoints_z is not None:
            depth = np.asarray(keypoints_z, dtype=np.float64)
            if depth.shape != (NUM_KEYPOINTS,):
                raise ValueError(
                    f"keypoints_z must have shape {(NUM_KEYPOINTS,)}, got {depth.shape}"
                )
        self._frame_size = (int(frame_size[0]), int(frame_size[1]))
        _ = _frame_diagonal(self._frame_size)  # validate eagerly

        frame = np.asarray(keypoints_xy, dtype=np.float64)
        point = (float(pinch_point_frame[0]), float(pinch_point_frame[1]))
        self._points.append(point)
        self._pinch_point = point

        is_pinching_now = self._compute_pinch_distance(frame, depth) < self._pinch_threshold
        self._pinching.append(is_pinching_now)
        self._update_tap_state(is_pinching_now)
        self._frame_counter += 1

    def detect(self) -> tuple[str, float]:
        """Resolve the current state to an interaction verb and a scalar magnitude.

        Returns:
            A ``(name, value)`` pair where ``name`` is a member of :data:`INTERACTION_CLASSES`.
            Priority is ``double_tap`` > ``tap`` > ``drag`` > ``hold`` > ``none``. The
            ``double_tap``/``tap`` latches each fire once per qualifying release. With fewer than
            :data:`MIN_FRAMES_FOR_DELTA` frames buffered the detector reports ``("none", 0.0)``.
        """
        if self._double_tap_pending:
            self._double_tap_pending = False
            self._tap_pending = False
            return DOUBLE_TAP, 1.0
        if self._tap_pending:
            self._tap_pending = False
            return TAP, 1.0

        if len(self._points) < MIN_FRAMES_FOR_DELTA:
            return NONE, IDLE_VALUE

        drag_result = self._detect_drag()
        if drag_result is not None:
            return drag_result

        if self._detect_hold():
            return HOLD, 1.0

        return NONE, IDLE_VALUE

    # ------------------------------------------------------------------------------------------- #
    # Internal helpers                                                                            #
    # ------------------------------------------------------------------------------------------- #
    def _compute_pinch_distance(
        self, frame: np.ndarray, depth: np.ndarray | None
    ) -> float:
        """Thumb-index pinch distance: 2D crop-space, or 3D when per-joint ``depth`` is supplied.

        With ``depth`` (a ``[NUM_KEYPOINTS]`` per-joint relative depth) the metric is the euclidean
        3D distance ``sqrt(dx^2 + dy^2 + (z_scale * dz)^2)``; with ``depth`` ``None`` it is the
        original 2D crop-space distance between THUMB_TIP and INDEX_FINGER_TIP.
        """
        delta_xy = frame[THUMB_TIP_INDEX] - frame[INDEX_TIP_INDEX]
        distance_squared = float(np.dot(delta_xy, delta_xy))
        if depth is not None:
            delta_z = self._z_scale * float(depth[THUMB_TIP_INDEX] - depth[INDEX_TIP_INDEX])
            distance_squared += delta_z * delta_z
        return float(np.sqrt(distance_squared))

    def _update_tap_state(self, is_pinching_now: bool) -> None:
        """Advance the pinch latch: a DOWN then UP within ``click_max_frames`` arms a tap.

        A tap-release within ``double_tap_frames`` (up-to-up) of the previous tap-release promotes
        the event to a ``double_tap`` instead.
        """
        if is_pinching_now and not self._is_pinching:
            self._pinch_down_frame = self._frame_counter
        elif not is_pinching_now and self._is_pinching and self._pinch_down_frame is not None:
            span = self._frame_counter - self._pinch_down_frame
            if span <= self._click_max_frames:
                self._register_tap_release()
            self._pinch_down_frame = None
        self._is_pinching = is_pinching_now

    def _register_tap_release(self) -> None:
        """Latch a tap, promoting to a double-tap if it falls within ``double_tap_frames``."""
        if (
            self._last_tap_frame is not None
            and self._frame_counter - self._last_tap_frame <= self._double_tap_frames
        ):
            self._double_tap_pending = True
            self._last_tap_frame = None
        else:
            self._tap_pending = True
            self._last_tap_frame = self._frame_counter

    def _detect_drag(self) -> tuple[str, float] | None:
        """Frame-space net pinch-point displacement over the window while pinching, else None."""
        if not self._is_pinching or self._frame_size is None:
            return None
        first = np.asarray(self._points[0], dtype=np.float64)
        last = np.asarray(self._points[-1], dtype=np.float64)
        magnitude = float(np.linalg.norm(last - first)) / _frame_diagonal(self._frame_size)
        if magnitude < self._drag_threshold:
            return None
        return DRAG, magnitude

    def _detect_hold(self) -> bool:
        """Whether the pinch has been held continuously for more than ``hold_frames``."""
        if not self._is_pinching or self._pinch_down_frame is None:
            return False
        return self._frame_counter - self._pinch_down_frame > self._hold_frames


class TwoHandInteractionController:
    """Fuses both hands' frame-space pinch points into the two-hand Vision-Pro interactions.

    Each :meth:`update` buffers the inter-hand geometry (distance, midpoint, angle) only on frames
    where BOTH hands are present AND both are pinching; any frame failing that gate clears the
    buffer so a partial window never produces a spurious zoom/rotate/pan.
    """

    def __init__(
        self,
        *,
        window_frames: int = 12,
        zoom_threshold: float = 0.03,
        rotate_threshold: float = 0.12,
        pan_threshold: float = 0.04,
        grace_frames: int = DEFAULT_GRACE_FRAMES,
    ) -> None:
        """Configure the two-hand controller.

        Args:
            window_frames: sliding-window length over which inter-hand deltas are measured.
            zoom_threshold: minimum |Δ inter-hand distance| over the window, as a fraction of the
                frame diagonal, to register a zoom.
            rotate_threshold: minimum |Δangle| over the window, in RADIANS, to register a rotate.
            pan_threshold: minimum |Δ midpoint| over the window, as a fraction of the frame
                diagonal, to register a pan.
            grace_frames: how many CONSECUTIVE not-both-pinching frames to ride through before
                clearing the window. ``0`` restores the old "clear on any gap" behaviour.

        Raises:
            ValueError: if any threshold/window argument is out of range.
        """
        if window_frames < MIN_FRAMES_FOR_DELTA:
            raise ValueError(
                f"window_frames must be >= {MIN_FRAMES_FOR_DELTA}, got {window_frames}"
            )
        if zoom_threshold <= IDLE_VALUE:
            raise ValueError(f"zoom_threshold must be positive, got {zoom_threshold}")
        if rotate_threshold <= IDLE_VALUE:
            raise ValueError(f"rotate_threshold must be positive, got {rotate_threshold}")
        if pan_threshold <= IDLE_VALUE:
            raise ValueError(f"pan_threshold must be positive, got {pan_threshold}")
        if grace_frames < 0:
            raise ValueError(f"grace_frames must be >= 0, got {grace_frames}")

        self._window_frames = window_frames
        self._zoom_threshold = zoom_threshold
        self._rotate_threshold = rotate_threshold
        self._pan_threshold = pan_threshold
        self._grace_frames = grace_frames

        self._distances: deque[float] = deque(maxlen=window_frames)
        self._angles: deque[float] = deque(maxlen=window_frames)
        self._midpoints: deque[tuple[float, float]] = deque(maxlen=window_frames)
        self._frame_size: tuple[int, int] | None = None
        self._miss_streak: int = 0  # consecutive not-both-pinching frames since the last good one

    def reset(self) -> None:
        """Clear the inter-hand geometry buffers."""
        self._distances.clear()
        self._angles.clear()
        self._midpoints.clear()
        self._frame_size = None
        self._miss_streak = 0

    def update(
        self,
        *,
        left: tuple[tuple[float, float], bool] | None,
        right: tuple[tuple[float, float], bool] | None,
        frame_size: tuple[int, int],
    ) -> None:
        """Buffer one frame's inter-hand geometry when both hands are present and pinching.

        Args:
            left: ``(pinch_point_frame, is_pinching)`` for the left hand, or ``None`` if absent.
            right: ``(pinch_point_frame, is_pinching)`` for the right hand, or ``None`` if absent.
            frame_size: ``(width, height)`` of the full frame for diagonal normalization.

        A frame where a hand is missing or not pinching is a "gap": up to ``grace_frames``
        consecutive gaps are ridden through (the existing buffer is kept but not extended), so a
        single flickered pinch / one-frame dropout no longer wipes an in-progress gesture. Only once
        the gap streak exceeds ``grace_frames`` is the buffer cleared, so deltas are still measured
        over an essentially-contiguous both-pinching run.
        """
        self._frame_size = (int(frame_size[0]), int(frame_size[1]))
        _ = _frame_diagonal(self._frame_size)  # validate eagerly

        if left is None or right is None or not left[1] or not right[1]:
            self._miss_streak += 1
            if self._miss_streak > self._grace_frames:
                self._distances.clear()
                self._angles.clear()
                self._midpoints.clear()
            return

        self._miss_streak = 0
        left_point = np.asarray(left[0], dtype=np.float64)
        right_point = np.asarray(right[0], dtype=np.float64)
        delta = right_point - left_point  # right-minus-left inter-hand vector
        self._distances.append(float(np.linalg.norm(delta)))
        self._angles.append(float(np.arctan2(delta[1], delta[0])))
        midpoint = (left_point + right_point) / TWO
        self._midpoints.append((float(midpoint[0]), float(midpoint[1])))

    def detect(self) -> tuple[str, float]:
        """Resolve the buffered inter-hand geometry to a two-hand verb and magnitude.

        Returns:
            A ``(name, value)`` pair where ``name`` is a member of :data:`INTERACTION_CLASSES`.
            Priority is zoom > rotate > pan > none. Returns ``("none", 0.0)`` until both hands have
            been pinching for at least :data:`MIN_FRAMES_FOR_DELTA` contiguous frames.
        """
        if len(self._distances) < MIN_FRAMES_FOR_DELTA or self._frame_size is None:
            return NONE, IDLE_VALUE

        zoom_result = self._detect_zoom()
        if zoom_result is not None:
            return zoom_result

        rotate_result = self._detect_rotate()
        if rotate_result is not None:
            return rotate_result

        pan_result = self._detect_pan()
        if pan_result is not None:
            return pan_result

        return NONE, IDLE_VALUE

    # ------------------------------------------------------------------------------------------- #
    # Internal helpers                                                                            #
    # ------------------------------------------------------------------------------------------- #
    def _detect_zoom(self) -> tuple[str, float] | None:
        """Net change in inter-hand distance over the window (diagonal-normalized), else None.

        Uses a least-squares net change over ALL buffered distances rather than first-vs-last, so a
        noisy endpoint can't flip the zoom direction.
        """
        assert self._frame_size is not None
        delta = _net_change_over_window(self._distances) / _frame_diagonal(self._frame_size)
        if abs(delta) < self._zoom_threshold:
            return None
        return (TWO_HAND_ZOOM_IN if delta > IDLE_VALUE else TWO_HAND_ZOOM_OUT), abs(delta)

    def _detect_rotate(self) -> tuple[str, float] | None:
        """Net angle change over the window (shortest-arc, radians), else None.

        ``y`` is screen-down, so a positive Δangle of ``atan2`` is a clockwise on-screen turn.
        """
        raw = self._angles[-1] - self._angles[0]
        delta = float(np.arctan2(np.sin(raw), np.cos(raw)))  # wrap to (-pi, pi]
        if abs(delta) < self._rotate_threshold:
            return None
        return (TWO_HAND_ROTATE_CW if delta > IDLE_VALUE else TWO_HAND_ROTATE_CCW), abs(delta)

    def _detect_pan(self) -> tuple[str, float] | None:
        """Net midpoint translation over the window (diagonal-normalized), else None.

        Each axis uses the same least-squares net change as zoom, so a jittered first/last midpoint
        sample can't inflate or deflate the pan magnitude.
        """
        assert self._frame_size is not None
        xs: deque[float] = deque(point[0] for point in self._midpoints)
        ys: deque[float] = deque(point[1] for point in self._midpoints)
        net_x = _net_change_over_window(xs)
        net_y = _net_change_over_window(ys)
        magnitude = float(np.hypot(net_x, net_y)) / _frame_diagonal(self._frame_size)
        if magnitude < self._pan_threshold:
            return None
        return TWO_HAND_PAN, magnitude


class PinchInteractionDetector(SingleHandInteractionDetector):
    """LEGACY thin shim — kept so existing 1-arg callers (e.g. ``src/demo_video.py``) don't break.

    The old API was ``add_frame(keypoints_xy)`` with crop-relative keypoints only. This subclass
    restores that 1-arg signature by deriving the frame-space pinch point from the crop-space
    thumb-index midpoint (treated as a unit-square "frame", so drag remains measurable in relative
    terms) and supplying a default :data:`_LEGACY_FRAME_SIZE`. New code should use
    :class:`SingleHandInteractionDetector` directly with a real full-frame pinch point.

    Only the single-hand subset (``tap`` / ``double_tap`` / ``hold`` / ``drag`` / ``none``) is
    available through this shim; the two-hand interactions require
    :class:`TwoHandInteractionController`.
    """

    def add_frame(  # type: ignore[override]
        self,
        keypoints_xy: np.ndarray,
        pinch_point_frame: tuple[float, float] | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> None:
        """Legacy 1-arg entry point: derive the frame-space point from crop keypoints if omitted."""
        expected_shape = (NUM_KEYPOINTS, COORD_DIM)
        if keypoints_xy.shape != expected_shape:
            raise ValueError(
                f"keypoints_xy must have shape {expected_shape}, got {keypoints_xy.shape}"
            )
        if pinch_point_frame is None:
            frame = np.asarray(keypoints_xy, dtype=np.float64)
            midpoint = (frame[THUMB_TIP_INDEX] + frame[INDEX_TIP_INDEX]) / TWO
            pinch_point_frame = (float(midpoint[0]), float(midpoint[1]))
        if frame_size is None:
            frame_size = _LEGACY_FRAME_SIZE
        super().add_frame(keypoints_xy, pinch_point_frame, frame_size)


# A crop-relative coordinate is in [0, 1]; treat it as a 1x1-pixel "frame" so the legacy shim's
# diagonal-normalized drag magnitude reduces to the raw crop-space midpoint displacement.
_LEGACY_FRAME_SIZE: tuple[int, int] = (1, 1)
