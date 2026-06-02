"""End-to-end smoke test for the compiled C++ inference worker.

Launches the real ``src/inference_cpp/build/inference_cpp_worker_main`` binary, publishes one
synthetic hand crop on its ZMQ crop endpoint, and asserts the worker streams back a JSON keypoint
message over its own WebSocket with the four required keys. Mirrors the wire/WS contract exercised
by ``tests/test_pipeline_e2e.py`` and ``tests/test_zmq_flow.py`` but against the native worker.

The test SKIPS cleanly when the binary or the pose model is absent (a box that did not build the
C++ worker), so it never fails CI that does not exercise the C++ path. It needs neither MediaPipe
nor a GPU: the worker runs the pose ONNX on the CPU EP and hosts the WebSocket itself.

Follows ``handgesture-train/python-testing-standards.md`` (pytest, no real dataset, deterministic).
"""

from __future__ import annotations

import asyncio
import json
import struct
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from src.contracts import NUM_KEYPOINTS
from src.localize.hand_localizer import encode_crop_message

# Test-local endpoints/ports chosen to NOT collide with a live pipeline (5557 / 8765 / 5556).
CPP_WORKER_BINARY = Path("src/inference_cpp/build/inference_cpp_worker_main")
POSE_MODEL = Path("checkpoints_rh/cnn/model.onnx")
TEST_CROP_ENDPOINT = "tcp://127.0.0.1:5601"
TEST_WS_PORT = 8799
TEST_WS_HOST = "127.0.0.1"

EXPECTED_COORD_DIM = 2
CROP_PIXELS = 128
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CONFIDENCE = 0.9
HANDEDNESS = "Right"

WS_MESSAGE_TIMEOUT_S = 20.0
PUBLISH_INTERVAL_S = 0.05
WORKER_SETTLE_S = 0.3

pytestmark = pytest.mark.skipif(
    not CPP_WORKER_BINARY.is_file() or not POSE_MODEL.is_file(),
    reason=(
        "C++ worker binary or pose model missing; build with "
        "`cmake -S src/inference_cpp -B src/inference_cpp/build -DCMAKE_BUILD_TYPE=Release "
        "-DOE_SANITIZE=OFF -DBUILD_TESTING=OFF && cmake --build src/inference_cpp/build -j`"
    ),
)


def _make_crop_parts() -> list[bytes]:
    """A byte-correct 5-part crop message carrying a real 128x128 JPEG."""
    import cv2

    crop = (np.random.rand(CROP_PIXELS, CROP_PIXELS, 3) * 255).astype(np.uint8)
    success, buffer = cv2.imencode(".jpg", crop)
    assert success, "cv2.imencode failed to produce a JPEG"
    return encode_crop_message(
        buffer.tobytes(),
        HANDEDNESS,
        CONFIDENCE,
        time.monotonic(),
        (0, 0, CROP_PIXELS, CROP_PIXELS),
        FRAME_WIDTH,
        FRAME_HEIGHT,
    )


async def _receive_one_message() -> dict[str, object]:
    """Connect a WS client and return the first decoded JSON payload (retrying past startup)."""
    import websockets

    uri = f"ws://{TEST_WS_HOST}:{TEST_WS_PORT}"
    deadline = time.monotonic() + WS_MESSAGE_TIMEOUT_S
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            async with websockets.connect(uri) as connection:
                raw = await asyncio.wait_for(connection.recv(), timeout=WS_MESSAGE_TIMEOUT_S)
                decoded = json.loads(raw)
                assert isinstance(decoded, dict)
                return decoded
        except (OSError, asyncio.TimeoutError) as exc:  # worker not bound yet -- retry
            last_error = exc
            await asyncio.sleep(PUBLISH_INTERVAL_S)
    raise AssertionError(f"no WebSocket message arrived within timeout: {last_error}")


def test_cpp_worker_streams_keypoint_message() -> None:
    """The C++ worker decodes a wire crop and emits a 4-key keypoint message over its WebSocket."""
    import zmq

    argv = [
        str(CPP_WORKER_BINARY),
        "--onnx",
        str(POSE_MODEL),
        "--no-control",
        "--no-interaction",
        "--crop-endpoint",
        TEST_CROP_ENDPOINT,
        "--ws-host",
        "0.0.0.0",
        "--ws-port",
        str(TEST_WS_PORT),
        "--coord-dim",
        str(EXPECTED_COORD_DIM),
    ]

    context = zmq.Context.instance()
    publisher = context.socket(zmq.PUB)
    publisher.bind(TEST_CROP_ENDPOINT)

    process = subprocess.Popen(argv)
    stop_publishing = threading.Event()

    def _publish_loop() -> None:
        # PUB/SUB has a slow-joiner: keep republishing so a crop lands after the worker's SUB
        # connects and after the WS client attaches.
        while not stop_publishing.is_set():
            publisher.send_multipart(_make_crop_parts())
            time.sleep(PUBLISH_INTERVAL_S)

    publisher_thread = threading.Thread(target=_publish_loop, daemon=True)
    try:
        assert process.poll() is None, "C++ worker exited immediately on startup"
        time.sleep(WORKER_SETTLE_S)
        publisher_thread.start()
        message = asyncio.run(_receive_one_message())
    finally:
        stop_publishing.set()
        publisher_thread.join(timeout=2.0)
        process.terminate()
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5.0)
        publisher.close(linger=0)

    # The four always-present keys of the pinned WebSocket contract.
    for key in ("keypoints", "handedness", "confidence", "ts"):
        assert key in message, f"required key {key!r} missing from {message!r}"
    assert message["handedness"] == HANDEDNESS
    assert isinstance(message["keypoints"], list)
    assert len(message["keypoints"]) == NUM_KEYPOINTS * EXPECTED_COORD_DIM
    assert all(isinstance(value, (int, float)) for value in message["keypoints"])


def test_crop_message_is_five_parts() -> None:
    """Guard the wire contract the worker decodes: exactly five parts, geometry is 6 int32."""
    parts = _make_crop_parts()
    assert len(parts) == 5
    geometry = struct.unpack("!6i", parts[2])
    assert geometry == (0, 0, CROP_PIXELS, CROP_PIXELS, FRAME_WIDTH, FRAME_HEIGHT)


# Hybrid mediapipe path: distinct endpoint/port so it never collides with the cnn test above.
HYBRID_CROP_ENDPOINT = "tcp://127.0.0.1:5603"
HYBRID_WS_PORT = 8796


def _make_crop_parts_with_landmarks(landmarks: list[float]) -> list[bytes]:
    """A 6-part crop message: a real JPEG plus the forwarded crop-relative pose landmarks."""
    import cv2

    crop = (np.random.rand(CROP_PIXELS, CROP_PIXELS, 3) * 255).astype(np.uint8)
    success, buffer = cv2.imencode(".jpg", crop)
    assert success
    return encode_crop_message(
        buffer.tobytes(),
        HANDEDNESS,
        CONFIDENCE,
        time.monotonic(),
        (0, 0, CROP_PIXELS, CROP_PIXELS),
        FRAME_WIDTH,
        FRAME_HEIGHT,
        pose_landmarks=landmarks,
    )


def test_cpp_worker_uses_forwarded_landmarks() -> None:
    """In --pose-provider mediapipe mode the worker echoes the forwarded landmarks as the pose.

    No CNN runs and no mirror is applied (real-hand landmarks), so with smoothing/interaction off
    the emitted keypoints must equal the crop-relative landmarks we sent on the optional 6th part.
    """
    import zmq

    # Distinct, recoverable crop-relative landmark values in [0, 1].
    landmarks = [round((i % 21) / 21.0, 4) for i in range(NUM_KEYPOINTS * EXPECTED_COORD_DIM)]

    argv = [
        str(CPP_WORKER_BINARY),
        "--pose-provider",
        "mediapipe",  # no --onnx: the worker uses wire landmarks, loads no CNN
        "--no-control",
        "--no-interaction",
        "--no-smoothing",
        "--crop-endpoint",
        HYBRID_CROP_ENDPOINT,
        "--ws-host",
        "0.0.0.0",
        "--ws-port",
        str(HYBRID_WS_PORT),
        "--coord-dim",
        str(EXPECTED_COORD_DIM),
    ]

    context = zmq.Context.instance()
    publisher = context.socket(zmq.PUB)
    publisher.bind(HYBRID_CROP_ENDPOINT)
    process = subprocess.Popen(argv)
    stop_publishing = threading.Event()

    def _publish_loop() -> None:
        while not stop_publishing.is_set():
            publisher.send_multipart(_make_crop_parts_with_landmarks(landmarks))
            time.sleep(PUBLISH_INTERVAL_S)

    publisher_thread = threading.Thread(target=_publish_loop, daemon=True)

    async def _receive() -> dict[str, object]:
        import websockets

        uri = f"ws://{TEST_WS_HOST}:{HYBRID_WS_PORT}"
        deadline = time.monotonic() + WS_MESSAGE_TIMEOUT_S
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                async with websockets.connect(uri) as connection:
                    raw = await asyncio.wait_for(connection.recv(), timeout=WS_MESSAGE_TIMEOUT_S)
                    decoded = json.loads(raw)
                    assert isinstance(decoded, dict)
                    return decoded
            except (OSError, asyncio.TimeoutError) as exc:
                last_error = exc
                await asyncio.sleep(PUBLISH_INTERVAL_S)
        raise AssertionError(f"no WebSocket message arrived within timeout: {last_error}")

    try:
        assert process.poll() is None, "C++ worker exited immediately on startup"
        time.sleep(WORKER_SETTLE_S)
        publisher_thread.start()
        message = asyncio.run(_receive())
    finally:
        stop_publishing.set()
        publisher_thread.join(timeout=2.0)
        process.terminate()
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5.0)
        publisher.close(linger=0)

    keypoints = message["keypoints"]
    assert isinstance(keypoints, list)
    assert len(keypoints) == NUM_KEYPOINTS * EXPECTED_COORD_DIM
    # The worker forwarded our landmarks verbatim (float32 round-trip tolerance).
    for sent, got in zip(landmarks, keypoints, strict=True):
        assert abs(sent - got) < 1e-5, f"forwarded landmark mismatch: sent {sent}, got {got}"
