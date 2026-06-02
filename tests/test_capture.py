"""Unit tests for the capture-stage wire helpers (``src/capture/gstreamer_capture.py``).

These exercise the pure ``encode_frame_message`` / ``decode_frame_message`` codec on synthetic
JPEG bytes. The module imports cleanly without GStreamer (``gi`` is imported lazily inside
``FrameCapture``), so no camera or ``gi`` is required here.
"""

from __future__ import annotations

import struct

import pytest

from src.capture.gstreamer_capture import (
    FRAME_MESSAGE_PART_COUNT,
    TIMESTAMP_STRUCT_FORMAT,
    decode_frame_message,
    encode_frame_message,
)

# A short, recognizable synthetic JPEG-like payload — the codec treats it as opaque bytes.
SYNTHETIC_JPEG: bytes = b"\xff\xd8\xff\xe0synthetic-frame-payload\xff\xd9"
SYNTHETIC_TIMESTAMP: float = 123456.789012


def test_module_imports_without_gstreamer() -> None:
    """The capture module must import without ``gi`` / GStreamer installed (lazy import)."""
    import src.capture.gstreamer_capture as capture_module

    assert hasattr(capture_module, "encode_frame_message")
    assert hasattr(capture_module, "decode_frame_message")


def test_encode_frame_message_layout() -> None:
    """Encoding yields exactly two parts: packed timestamp followed by the JPEG payload."""
    parts = encode_frame_message(SYNTHETIC_JPEG, SYNTHETIC_TIMESTAMP)

    assert len(parts) == FRAME_MESSAGE_PART_COUNT
    assert parts[1] == SYNTHETIC_JPEG
    # part 0 is the 8-byte big-endian IEEE-754 double timestamp.
    (unpacked,) = struct.unpack(TIMESTAMP_STRUCT_FORMAT, parts[0])
    assert unpacked == SYNTHETIC_TIMESTAMP


def test_frame_message_round_trip_exact() -> None:
    """Encode then decode returns the original JPEG bytes and exact timestamp (struct double)."""
    parts = encode_frame_message(SYNTHETIC_JPEG, SYNTHETIC_TIMESTAMP)
    jpeg_bytes, timestamp = decode_frame_message(parts)

    assert jpeg_bytes == SYNTHETIC_JPEG
    # ``!d`` is a C double round-trip, so equality is exact (serialization, not arithmetic).
    assert timestamp == SYNTHETIC_TIMESTAMP


def test_frame_message_round_trip_empty_payload() -> None:
    """An empty JPEG payload still round-trips cleanly (boundary case)."""
    parts = encode_frame_message(b"", 0.0)
    jpeg_bytes, timestamp = decode_frame_message(parts)

    assert jpeg_bytes == b""
    assert timestamp == 0.0


def test_decode_rejects_wrong_part_count() -> None:
    """A message with the wrong number of parts raises ``ValueError``."""
    too_few = [struct.pack(TIMESTAMP_STRUCT_FORMAT, SYNTHETIC_TIMESTAMP)]
    too_many = [*encode_frame_message(SYNTHETIC_JPEG, SYNTHETIC_TIMESTAMP), b"extra"]

    with pytest.raises(ValueError, match="2 parts"):
        decode_frame_message(too_few)
    with pytest.raises(ValueError, match="2 parts"):
        decode_frame_message(too_many)


def test_decode_rejects_malformed_timestamp() -> None:
    """A timestamp part that is not 8 bytes raises ``ValueError`` (unpack failure)."""
    malformed = [b"\x00\x01\x02", SYNTHETIC_JPEG]  # 3 bytes, not a valid double

    with pytest.raises(ValueError, match="malformed frame timestamp"):
        decode_frame_message(malformed)
