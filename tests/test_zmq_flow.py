"""End-to-end in-process IPC test for the inference data plane (synthetic, no camera/model).

Builds the full wire path with the pure helpers and in-process ZeroMQ sockets:

    capture (PUB) -> frame -> localizer (SUB+PUB) -> crop -> pose worker (SUB) -> KeypointMessage

* The capture stage publishes a synthetic frame via ``encode_frame_message``.
* The localizer step decodes the frame, then (bypassing real MediaPipe) feeds a known crop +
  bbox-derived metadata through ``encode_crop_message``.
* A stub pose worker decodes the crop, runs the real ``preprocess_crop`` plus a deterministic
  fake "model", and builds a ``KeypointMessage`` via ``build_keypoint_message``.

Sockets use ``inproc://`` on a single shared ``zmq.Context`` (inproc requires a shared context).
Every receive polls with a generous timeout so the test can never hang; sockets and context are
torn down in ``finally``. No real model is needed, so this is NOT marked ``@pytest.mark.gpu``.
"""

from __future__ import annotations

import json
import struct
import uuid
from collections.abc import Iterator

import numpy as np
import pytest
import zmq

from src.capture.gstreamer_capture import decode_frame_message, encode_frame_message
from src.contracts import (
    CROP_SIZE,
    NUM_KEYPOINTS,
    build_keypoint_message,
    square_and_pad,
)
from src.inference.infer_server import preprocess_crop
from src.localize.hand_localizer import (
    RIGHT_HAND_LABEL,
    decode_crop_message,
    encode_crop_message,
    landmarks_to_bbox,
)

COORD_DIM: int = 2
CHANNELS: int = 3
RECV_TIMEOUT_MS: int = 2000  # generous; the flow is in-process so this is a hang guard, not a SLA
PUBLISH_ATTEMPTS: int = 50  # retry publishing to defeat PUB/SUB slow-joiner
PUBLISH_GAP_MS: int = 20
IMAGE_WIDTH: int = 640
IMAGE_HEIGHT: int = 480


@pytest.fixture()
def zmq_context() -> Iterator[zmq.Context]:
    """A dedicated ZMQ context for inproc sockets, terminated after the test."""
    context = zmq.Context()
    try:
        yield context
    finally:
        context.term()


def _unique_endpoint(tag: str) -> str:
    """A unique inproc endpoint so concurrent tests/agents never collide."""
    return f"inproc://{tag}-{uuid.uuid4().hex}"


def _make_synthetic_jpeg_crop() -> np.ndarray:
    """A deterministic CROP_SIZE x CROP_SIZE x 3 BGR crop with distinct per-channel values."""
    crop = np.zeros((CROP_SIZE, CROP_SIZE, CHANNELS), dtype=np.uint8)
    crop[:, :, 0] = 10  # B
    crop[:, :, 1] = 20  # G
    crop[:, :, 2] = 30  # R
    return crop


def _stub_model(crop_chw: np.ndarray) -> list[float]:
    """A deterministic stand-in for the ONNX model: emit 21*D keypoints derived from the crop.

    Uses the preprocessed tensor's channel means so the output is a real function of the input
    but needs no onnxruntime. Returns a flat row-major list of length NUM_KEYPOINTS * COORD_DIM.
    """
    base = float(crop_chw.mean())
    keypoints: list[float] = []
    for k in range(NUM_KEYPOINTS):
        for d in range(COORD_DIM):
            keypoints.append(base + k * 0.001 + d * 0.0001)
    return keypoints


def _recv_multipart_with_timeout(socket: zmq.Socket, timeout_ms: int) -> list[bytes] | None:
    """Poll a socket once for up to ``timeout_ms`` and return the multipart message, or None."""
    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)
    events = dict(poller.poll(timeout_ms))
    poller.unregister(socket)
    if socket in events:
        return socket.recv_multipart()
    return None


def _publish_until_received(
    pub_socket: zmq.Socket,
    sub_socket: zmq.Socket,
    message: list[bytes],
) -> list[bytes]:
    """Repeatedly publish ``message`` while polling ``sub_socket``, defeating the slow-joiner.

    PUB/SUB drops messages sent before the SUB connection completes, so a single send may be lost.
    Retry up to ``PUBLISH_ATTEMPTS`` times until one lands or the attempts run out.
    """
    for _ in range(PUBLISH_ATTEMPTS):
        pub_socket.send_multipart(message)
        received = _recv_multipart_with_timeout(sub_socket, PUBLISH_GAP_MS)
        if received is not None:
            return received
    # Final long-timeout attempt before giving up.
    pub_socket.send_multipart(message)
    received = _recv_multipart_with_timeout(sub_socket, RECV_TIMEOUT_MS)
    assert received is not None, "no message received within timeout (slow joiner not resolved)"
    return received


def test_end_to_end_frame_to_keypoints(zmq_context: zmq.Context) -> None:
    """A synthetic frame flows capture -> localizer -> pose worker, yielding a valid payload."""
    capture_endpoint = _unique_endpoint("capture")
    crop_endpoint = _unique_endpoint("crop")

    capture_pub: zmq.Socket | None = None
    localizer_sub: zmq.Socket | None = None
    localizer_pub: zmq.Socket | None = None
    worker_sub: zmq.Socket | None = None
    try:
        # --- wire up the data-plane sockets (PUB binds, SUB connects) --- #
        capture_pub = zmq_context.socket(zmq.PUB)
        capture_pub.setsockopt(zmq.LINGER, 0)
        capture_pub.bind(capture_endpoint)

        localizer_sub = zmq_context.socket(zmq.SUB)
        localizer_sub.setsockopt(zmq.LINGER, 0)
        localizer_sub.setsockopt(zmq.SUBSCRIBE, b"")
        localizer_sub.connect(capture_endpoint)

        localizer_pub = zmq_context.socket(zmq.PUB)
        localizer_pub.setsockopt(zmq.LINGER, 0)
        localizer_pub.bind(crop_endpoint)

        worker_sub = zmq_context.socket(zmq.SUB)
        worker_sub.setsockopt(zmq.LINGER, 0)
        worker_sub.setsockopt(zmq.SUBSCRIBE, b"")
        worker_sub.connect(crop_endpoint)

        # --- capture stage: publish a synthetic frame --- #
        synthetic_jpeg = b"\xff\xd8synthetic-frame\xff\xd9"
        capture_ts = 4242.5
        frame_message = encode_frame_message(synthetic_jpeg, capture_ts)
        received_frame = _publish_until_received(capture_pub, localizer_sub, frame_message)

        # --- localizer stage: decode the frame, derive a crop box, publish a crop --- #
        decoded_jpeg, decoded_ts = decode_frame_message(received_frame)
        assert decoded_jpeg == synthetic_jpeg
        assert decoded_ts == capture_ts

        # Bypass real MediaPipe: use a known set of normalized landmarks for the bbox.
        landmarks = [(0.40, 0.45), (0.60, 0.55), (0.50, 0.40)]
        bbox = landmarks_to_bbox(landmarks, IMAGE_WIDTH, IMAGE_HEIGHT)
        crop_box = square_and_pad(bbox, IMAGE_WIDTH, IMAGE_HEIGHT)
        assert crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]  # non-degenerate

        crop_bgr = _make_synthetic_jpeg_crop()
        crop_payload = crop_bgr.tobytes()  # opaque crop bytes on the wire
        detection_confidence = 0.9
        frame_width, frame_height = 640, 480
        crop_message = encode_crop_message(
            crop_payload, RIGHT_HAND_LABEL, detection_confidence, decoded_ts,
            crop_box, frame_width, frame_height,
        )
        received_crop = _publish_until_received(localizer_pub, worker_sub, crop_message)

        # --- pose worker stage: decode the crop, run the stub model, build the payload --- #
        (
            crop_bytes,
            handedness,
            confidence,
            timestamp,
            decoded_crop_box,
            decoded_frame_width,
            decoded_frame_height,
        ) = decode_crop_message(received_crop)
        assert handedness == RIGHT_HAND_LABEL
        assert confidence == detection_confidence
        assert timestamp == capture_ts
        assert tuple(decoded_crop_box) == tuple(crop_box)
        assert (decoded_frame_width, decoded_frame_height) == (frame_width, frame_height)

        recovered_crop = np.frombuffer(crop_bytes, dtype=np.uint8).reshape(
            CROP_SIZE, CROP_SIZE, CHANNELS
        )
        crop_chw = preprocess_crop(recovered_crop)
        keypoints = _stub_model(crop_chw)
        payload = build_keypoint_message(
            keypoints=keypoints,
            handedness=handedness,
            confidence=confidence,
            ts=timestamp,
        )

        # --- assert a well-formed JSON keypoint message is emitted --- #
        payload_json = json.dumps(payload)
        reloaded = json.loads(payload_json)
        assert {"keypoints", "handedness", "confidence", "ts"} <= set(reloaded)
        assert len(reloaded["keypoints"]) == NUM_KEYPOINTS * COORD_DIM
        assert all(isinstance(v, float) for v in reloaded["keypoints"])
        assert reloaded["handedness"] == RIGHT_HAND_LABEL
        assert reloaded["confidence"] == detection_confidence
        assert reloaded["ts"] == capture_ts
    finally:
        for socket in (capture_pub, localizer_sub, localizer_pub, worker_sub):
            if socket is not None:
                socket.close(linger=0)


def test_timestamp_propagates_unchanged_across_stages(zmq_context: zmq.Context) -> None:
    """The capture timestamp survives the frame->crop hop exactly (struct double round-trip)."""
    capture_endpoint = _unique_endpoint("capture-ts")
    capture_ts = 1234.56789

    capture_pub = zmq_context.socket(zmq.PUB)
    capture_pub.setsockopt(zmq.LINGER, 0)
    capture_pub.bind(capture_endpoint)
    localizer_sub = zmq_context.socket(zmq.SUB)
    localizer_sub.setsockopt(zmq.LINGER, 0)
    localizer_sub.setsockopt(zmq.SUBSCRIBE, b"")
    localizer_sub.connect(capture_endpoint)
    try:
        frame_message = encode_frame_message(b"jpeg", capture_ts)
        received = _publish_until_received(capture_pub, localizer_sub, frame_message)
        _, decoded_ts = decode_frame_message(received)
        # Re-pack into the crop message and verify it still equals the original.
        crop_message = encode_crop_message(
            b"crop", RIGHT_HAND_LABEL, 1.0, decoded_ts, (0, 0, 128, 128), 640, 480
        )
        (ts_back,) = struct.unpack("!d", crop_message[0])
        assert ts_back == capture_ts
    finally:
        capture_pub.close(linger=0)
        localizer_sub.close(linger=0)
