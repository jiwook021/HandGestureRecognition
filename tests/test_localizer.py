"""Unit tests for the localizer-stage pure helpers (``src/localize/hand_localizer.py``).

Covers ``landmarks_to_bbox`` (synthetic normalized landmarks -> pixel bbox feeding
``square_and_pad``) and the ``encode_crop_message`` / ``decode_crop_message`` codec. The module
imports without ``mediapipe`` (imported lazily inside ``HandLocalizer``); the geometry and codec
helpers carry no MediaPipe dependency.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
import pytest

from src.contracts import square_and_pad
from src.localize.hand_localizer import (
    CONFIDENCE_STRUCT_FORMAT,
    CROP_MESSAGE_PART_COUNT,
    GEOMETRY_STRUCT_FORMAT,
    HANDS_BOTH,
    HANDS_LEFT,
    HANDS_RIGHT,
    LEFT_HAND_LABEL,
    RIGHT_HAND_LABEL,
    TIMESTAMP_STRUCT_FORMAT,
    _landmarks_to_crop_relative,
    _resolve_hands_filter,
    _select_crops_from_detection,
    decode_crop_message,
    encode_crop_message,
    landmarks_to_bbox,
    locate_hands,
)

IMAGE_WIDTH: int = 640
IMAGE_HEIGHT: int = 480
CROP_SIZE_PX: int = 224
# A representative crop_box (left, top, right, bottom) in source-frame pixels for codec tests.
SAMPLE_CROP_BOX: tuple[int, int, int, int] = (100, 80, 324, 304)


def test_module_imports_without_mediapipe() -> None:
    """The localizer module must import without ``mediapipe`` installed (lazy import)."""
    import src.localize.hand_localizer as localizer_module

    assert hasattr(localizer_module, "landmarks_to_bbox")
    assert hasattr(localizer_module, "encode_crop_message")


def test_landmarks_to_bbox_basic_pixel_box() -> None:
    """Normalized landmarks map to the expected min/max pixel bounding box."""
    landmarks = [(0.25, 0.5), (0.75, 0.5), (0.5, 0.25), (0.5, 0.75)]
    x_min, y_min, x_max, y_max = landmarks_to_bbox(landmarks, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert x_min == pytest.approx(0.25 * IMAGE_WIDTH)
    assert x_max == pytest.approx(0.75 * IMAGE_WIDTH)
    assert y_min == pytest.approx(0.25 * IMAGE_HEIGHT)
    assert y_max == pytest.approx(0.75 * IMAGE_HEIGHT)


def test_landmarks_to_bbox_accepts_numpy_array() -> None:
    """An (N, 2) numpy array of normalized coords produces the same bbox as a list of pairs."""
    coords = np.array([[0.1, 0.2], [0.4, 0.6], [0.3, 0.9]], dtype=np.float32)
    bbox = landmarks_to_bbox(coords, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert bbox[0] == pytest.approx(0.1 * IMAGE_WIDTH)
    assert bbox[1] == pytest.approx(0.2 * IMAGE_HEIGHT)
    assert bbox[2] == pytest.approx(0.4 * IMAGE_WIDTH)
    assert bbox[3] == pytest.approx(0.9 * IMAGE_HEIGHT)


def test_landmarks_to_bbox_feeds_square_and_pad() -> None:
    """The bbox flows straight into ``square_and_pad`` and yields a valid in-bounds square box."""
    landmarks = [(0.4, 0.45), (0.6, 0.55)]  # a small centered hand
    bbox = landmarks_to_bbox(landmarks, IMAGE_WIDTH, IMAGE_HEIGHT)
    left, top, right, bottom = square_and_pad(bbox, IMAGE_WIDTH, IMAGE_HEIGHT)

    # Crop box is clamped to the image and non-degenerate.
    assert 0 <= left < right <= IMAGE_WIDTH
    assert 0 <= top < bottom <= IMAGE_HEIGHT
    # Away from any border this crop is square (padding makes it so before clamping).
    assert (right - left) == (bottom - top)


def test_landmarks_to_bbox_rejects_empty() -> None:
    """An empty landmark set raises ``ValueError``."""
    with pytest.raises(ValueError, match="non-empty"):
        landmarks_to_bbox(np.empty((0, 2), dtype=np.float32), IMAGE_WIDTH, IMAGE_HEIGHT)


def test_landmarks_to_bbox_rejects_bad_shape() -> None:
    """Landmarks that are not (N, 2) raise ``ValueError``."""
    bad = np.zeros((5, 3), dtype=np.float32)  # 3 cols, not (N, 2)
    with pytest.raises(ValueError, match=r"\(N, 2\)"):
        landmarks_to_bbox(bad, IMAGE_WIDTH, IMAGE_HEIGHT)


def test_landmarks_to_bbox_rejects_nonpositive_dims() -> None:
    """Non-positive image dimensions raise ``ValueError``."""
    with pytest.raises(ValueError, match="image dims"):
        landmarks_to_bbox([(0.5, 0.5)], 0, IMAGE_HEIGHT)


def test_landmarks_to_crop_relative_maps_box_corners_and_center() -> None:
    """Full-frame landmarks map to crop-relative [0,1] via the crop box: corners 0/1, center 0.5."""
    left, top, right, bottom = SAMPLE_CROP_BOX
    # Full-frame NORMALIZED landmarks at the crop box's top-left, center, and bottom-right.
    normalized = [
        (left / IMAGE_WIDTH, top / IMAGE_HEIGHT),
        ((left + right) / 2 / IMAGE_WIDTH, (top + bottom) / 2 / IMAGE_HEIGHT),
        (right / IMAGE_WIDTH, bottom / IMAGE_HEIGHT),
    ]
    flat = _landmarks_to_crop_relative(normalized, SAMPLE_CROP_BOX, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(flat) == 2 * len(normalized)
    assert flat[0] == pytest.approx(0.0)  # top-left x
    assert flat[1] == pytest.approx(0.0)  # top-left y
    assert flat[2] == pytest.approx(0.5)  # center x
    assert flat[3] == pytest.approx(0.5)  # center y
    assert flat[4] == pytest.approx(1.0)  # bottom-right x
    assert flat[5] == pytest.approx(1.0)  # bottom-right y


def test_landmarks_to_crop_relative_round_trips_to_full_frame() -> None:
    """crop-relative -> full-frame pixel via the crop box recovers the original landmark pixel."""
    left, top, right, bottom = SAMPLE_CROP_BOX
    normalized = [(0.3, 0.4), (0.55, 0.6)]
    flat = _landmarks_to_crop_relative(normalized, SAMPLE_CROP_BOX, IMAGE_WIDTH, IMAGE_HEIGHT)
    for index, (full_x, full_y) in enumerate(normalized):
        crop_x, crop_y = flat[2 * index], flat[2 * index + 1]
        assert left + crop_x * (right - left) == pytest.approx(full_x * IMAGE_WIDTH)
        assert top + crop_y * (bottom - top) == pytest.approx(full_y * IMAGE_HEIGHT)


def test_crop_message_round_trip_exact() -> None:
    """Encode then decode round-trips crop, handedness, confidence, timestamp, and geometry."""
    crop_bytes = b"\xff\xd8opaque-crop-jpeg\xff\xd9"
    handedness = RIGHT_HAND_LABEL
    confidence = 0.875
    timestamp = 98765.4321

    parts = encode_crop_message(
        crop_bytes, handedness, confidence, timestamp, SAMPLE_CROP_BOX, IMAGE_WIDTH, IMAGE_HEIGHT
    )
    assert len(parts) == CROP_MESSAGE_PART_COUNT

    (
        decoded_crop,
        decoded_hand,
        decoded_conf,
        decoded_ts,
        decoded_box,
        decoded_w,
        decoded_h,
    ) = decode_crop_message(parts)
    assert decoded_crop == crop_bytes
    assert decoded_hand == handedness
    # ``!d`` round-trips exactly.
    assert decoded_conf == confidence
    assert decoded_ts == timestamp
    # ``!6i`` round-trips the integers exactly.
    assert decoded_box == SAMPLE_CROP_BOX
    assert isinstance(decoded_box, tuple)
    assert all(isinstance(value, int) for value in decoded_box)
    assert decoded_w == IMAGE_WIDTH
    assert decoded_h == IMAGE_HEIGHT


def test_crop_message_part_layout() -> None:
    """Parts are [timestamp(8B), confidence(8B), geometry(6*4B), handedness(utf-8), crop bytes]."""
    parts = encode_crop_message(
        b"crop", "Right", 0.5, 1.0, SAMPLE_CROP_BOX, IMAGE_WIDTH, IMAGE_HEIGHT
    )
    (ts,) = struct.unpack(TIMESTAMP_STRUCT_FORMAT, parts[0])
    (conf,) = struct.unpack(CONFIDENCE_STRUCT_FORMAT, parts[1])
    left, top, right, bottom, width, height = struct.unpack(GEOMETRY_STRUCT_FORMAT, parts[2])

    assert ts == 1.0
    assert conf == 0.5
    assert (left, top, right, bottom) == SAMPLE_CROP_BOX
    assert (width, height) == (IMAGE_WIDTH, IMAGE_HEIGHT)
    assert parts[3] == b"Right"
    assert parts[4] == b"crop"


def test_decode_crop_rejects_wrong_part_count() -> None:
    """A crop message with the wrong number of parts raises ``ValueError``."""
    with pytest.raises(ValueError, match="5 parts"):
        decode_crop_message([b"only-one-part"])


def _valid_geometry_part() -> bytes:
    """Pack a valid geometry part (crop_box + frame size) for malformed-field tests."""
    left, top, right, bottom = SAMPLE_CROP_BOX
    return struct.pack(GEOMETRY_STRUCT_FORMAT, left, top, right, bottom, IMAGE_WIDTH, IMAGE_HEIGHT)


def test_decode_crop_rejects_malformed_numeric_field() -> None:
    """A timestamp part that is not 8 bytes raises ``ValueError`` (geometry/conf valid)."""
    malformed = [
        b"\x00\x01",
        struct.pack(CONFIDENCE_STRUCT_FORMAT, 0.5),
        _valid_geometry_part(),
        b"Right",
        b"crop",
    ]
    with pytest.raises(ValueError, match="malformed crop numeric field"):
        decode_crop_message(malformed)


def test_decode_crop_rejects_malformed_geometry_field() -> None:
    """A geometry part that is not 6 int32s raises ``ValueError``."""
    malformed = [
        struct.pack(TIMESTAMP_STRUCT_FORMAT, 1.0),
        struct.pack(CONFIDENCE_STRUCT_FORMAT, 0.5),
        b"\x00\x01\x02",  # too short for ``!6i``
        b"Right",
        b"crop",
    ]
    with pytest.raises(ValueError, match="malformed crop numeric field"):
        decode_crop_message(malformed)


# --------------------------------------------------------------------------------------------- #
# Hand-selection filter logic (``locate_hands`` core, tested via the mediapipe-free helper)      #
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _FakeLandmark:
    """Stub for a single MediaPipe normalized landmark (``.x`` / ``.y`` in ``[0, 1]``)."""

    x: float
    y: float


@dataclass(frozen=True)
class _FakeCategory:
    """Stub for a MediaPipe handedness ``Category`` (``.category_name`` / ``.score``)."""

    category_name: str
    score: float


@dataclass(frozen=True)
class _FakeDetection:
    """Stub mimicking a MediaPipe ``HandLandmarkerResult`` for the selection helper."""

    hand_landmarks: list[list[_FakeLandmark]]
    handedness: list[list[_FakeCategory]]


def _two_hand_detection() -> _FakeDetection:
    """A fake detection with one Left hand and one Right hand, each a small centered box."""
    left_landmarks = [_FakeLandmark(0.20, 0.40), _FakeLandmark(0.35, 0.60)]
    right_landmarks = [_FakeLandmark(0.60, 0.40), _FakeLandmark(0.75, 0.60)]
    return _FakeDetection(
        hand_landmarks=[left_landmarks, right_landmarks],
        handedness=[
            [_FakeCategory(LEFT_HAND_LABEL, 0.91)],
            [_FakeCategory(RIGHT_HAND_LABEL, 0.97)],
        ],
    )


def _select(wanted_label: str | None) -> list[tuple[str, float]]:
    """Run the selection helper on the two-hand stub; return ``[(label, score), ...]``."""
    frame_bgr = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
    crops = _select_crops_from_detection(
        _two_hand_detection(), frame_bgr, wanted_label, CROP_SIZE_PX
    )
    for crop_bgr, _label, _conf, _box, _landmarks in crops:
        assert crop_bgr.shape == (CROP_SIZE_PX, CROP_SIZE_PX, 3)
        assert crop_bgr.dtype == np.uint8
    return [(label, conf) for _crop, label, conf, _box, _lm in crops]


def test_locate_hands_filter_both_returns_two_real_labels() -> None:
    """``both`` keeps every detected hand with its REAL MediaPipe handedness label."""
    selected = _select(_resolve_hands_filter(HANDS_BOTH))

    assert len(selected) == 2
    assert {label for label, _conf in selected} == {LEFT_HAND_LABEL, RIGHT_HAND_LABEL}


def test_locate_hands_filter_right_returns_one_right() -> None:
    """``right`` keeps only the Right hand, with its true confidence."""
    selected = _select(_resolve_hands_filter(HANDS_RIGHT))

    assert selected == [(RIGHT_HAND_LABEL, pytest.approx(0.97))]


def test_locate_hands_filter_left_returns_one_left() -> None:
    """``left`` keeps only the Left hand, with its true confidence."""
    selected = _select(_resolve_hands_filter(HANDS_LEFT))

    assert selected == [(LEFT_HAND_LABEL, pytest.approx(0.91))]


def test_locate_hands_filter_empty_detection_returns_empty() -> None:
    """A detection with no hands yields no crops for any filter."""
    frame_bgr = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
    empty = _FakeDetection(hand_landmarks=[], handedness=[])

    assert _select_crops_from_detection(empty, frame_bgr, None, CROP_SIZE_PX) == []


def test_resolve_hands_filter_is_case_insensitive() -> None:
    """The selector accepts mixed-case values and maps to the MediaPipe label (or ``None``)."""
    assert _resolve_hands_filter("Right") == RIGHT_HAND_LABEL
    assert _resolve_hands_filter("LEFT") == LEFT_HAND_LABEL
    assert _resolve_hands_filter(HANDS_BOTH) is None


def test_resolve_hands_filter_rejects_unknown() -> None:
    """An unknown selector raises ``ValueError``."""
    with pytest.raises(ValueError, match="hands must be one of"):
        _resolve_hands_filter("both-hands")


class _FakeLandmarker:
    """Stub ``HandLandmarker`` whose ``detect`` ignores its image and returns a two-hand result."""

    def detect(self, _mp_image: object) -> _FakeDetection:
        return _two_hand_detection()


def test_locate_hands_end_to_end_filters() -> None:
    """``locate_hands`` itself wires the filter through and returns REAL handedness labels.

    Exercises the public entry point (not just the helper) so the
    ``_resolve_hands_filter`` -> ``_select_crops_from_detection`` wiring is covered. Guarded by
    ``importorskip`` because ``locate_hands`` builds an ``mp.Image`` before calling ``detect``.
    """
    pytest.importorskip("mediapipe")
    frame_bgr = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
    landmarker = _FakeLandmarker()

    both = locate_hands(frame_bgr, landmarker, hands=HANDS_BOTH, crop_size=CROP_SIZE_PX)
    assert {label for _crop, label, _conf, _box, _lm in both} == {LEFT_HAND_LABEL, RIGHT_HAND_LABEL}

    right = locate_hands(frame_bgr, landmarker, hands=HANDS_RIGHT, crop_size=CROP_SIZE_PX)
    assert [label for _crop, label, _conf, _box, _lm in right] == [RIGHT_HAND_LABEL]

    left = locate_hands(frame_bgr, landmarker, hands=HANDS_LEFT, crop_size=CROP_SIZE_PX)
    assert [label for _crop, label, _conf, _box, _lm in left] == [LEFT_HAND_LABEL]
