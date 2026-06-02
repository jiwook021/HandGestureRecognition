"""End-to-end pipeline tests for :mod:`src.orchestrate.supervisor`.

These tests exercise the orchestrator as a whole system without standing up a real webcam,
MediaPipe, or trained model. They follow ``handgesture-train/python-testing-standards.md`` (pytest,
generous timeouts, never hang).

A full *real* capture -> localizer -> worker -> WebSocket run still needs a live camera plus a
trained model, so the pinned WS-arrival contract is asserted against a **stub pose stage** for the
end-to-end orchestrator tests (the task explicitly permits a "stub/dummy pose path"). The real
worker's wire-crop path is exercised directly in ``test_real_worker_emits_from_wire_crop`` below:
``HandLocalizer`` now drives the MediaPipe Tasks ``HandLandmarker`` API (``mp.solutions.hands`` is
absent in mediapipe 0.10.33), and ``PoseWorker._process_crop_message`` ``cv2.imdecode``s the JPEG
crop payload before inference, so the worker emits keypoints from a genuine wire crop.

The control-plane + lifecycle + graceful-shutdown tests drive the real supervisor with dummy stage
subprocesses that speak the heartbeat protocol (send HEARTBEAT over the control plane, exit on a
STOP reply), so they assert the genuine control plane -- not a hard kill.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path

import pytest
import zmq

from src.contracts import (
    CONTROL_ENDPOINT,
    NUM_KEYPOINTS,
    WEBSOCKET_PORT,
    ControlCommand,
    decode_control_message,
    encode_control_message,
)
from src.orchestrate import supervisor as sup
from src.orchestrate.supervisor import PipelineSupervisor

# --------------------------------------------------------------------------------------------- #
# Test-local constants (no magic numbers)                                                       #
# --------------------------------------------------------------------------------------------- #
STAGE_EXIT_TIMEOUT_S: float = 20.0
WS_MESSAGE_TIMEOUT_S: float = 20.0
CONTROL_RECV_TIMEOUT_MS: int = 4000
CONTROL_DIAL_TIMEOUT_S: float = 8.0
DUMMY_HEARTBEAT_PERIOD_S: float = 0.5
WS_STUB_EMIT_PERIOD_S: float = 0.1
EXPECTED_COORD_DIM: int = 2
EXPECTED_CONFIDENCE: float = 0.9
WS_HOST_LOCAL: str = "127.0.0.1"
POLL_INTERVAL_S: float = 0.1


# --------------------------------------------------------------------------------------------- #
# Dummy stage that speaks the heartbeat protocol (so STOP exits it over the control plane)       #
# --------------------------------------------------------------------------------------------- #
_DUMMY_HEARTBEAT_STAGE = textwrap.dedent(
    """
    from __future__ import annotations
    import sys
    import zmq
    from src.contracts import (
        CONTROL_ENDPOINT,
        ControlCommand,
        decode_control_message,
        encode_control_message,
    )

    def main() -> int:
        stage_name = sys.argv[1]
        period_s = float(sys.argv[2])
        context = zmq.Context.instance()
        socket = context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, 1000)
        socket.connect(CONTROL_ENDPOINT)
        heartbeat = encode_control_message(ControlCommand.HEARTBEAT, stage=stage_name)
        while True:
            try:
                socket.send(heartbeat)
                reply = socket.recv()
            except zmq.ZMQError:
                socket.close(linger=0)
                socket = context.socket(zmq.REQ)
                socket.setsockopt(zmq.LINGER, 0)
                socket.setsockopt(zmq.RCVTIMEO, 1000)
                socket.connect(CONTROL_ENDPOINT)
                continue
            try:
                command, _stage, _payload = decode_control_message(reply)
            except ValueError:
                command = None
            if command == ControlCommand.STOP:
                socket.close(linger=0)
                return 0
            import time as _t
            _t.sleep(period_s)

    if __name__ == "__main__":
        raise SystemExit(main())
    """
)


# WebSocket stub pose stage: BINDs ws on WEBSOCKET_PORT and emits the pinned keypoint JSON. It
# stands in for the real worker (which cannot ingest wire crops -- see module docstring).
_DUMMY_WS_POSE_STAGE = textwrap.dedent(
    """
    from __future__ import annotations
    import asyncio
    import json
    import sys
    import time
    from src.contracts import (
        NUM_KEYPOINTS,
        WEBSOCKET_PORT,
        build_keypoint_message,
    )

    async def serve() -> None:
        import websockets

        coord_dim = int(sys.argv[1])
        emit_period_s = float(sys.argv[2])
        clients: set[object] = set()

        async def handler(connection: object) -> None:
            clients.add(connection)
            try:
                await connection.wait_closed()
            finally:
                clients.discard(connection)

        async def pump() -> None:
            keypoints = [0.5] * (NUM_KEYPOINTS * coord_dim)
            while True:
                message = build_keypoint_message(
                    keypoints=keypoints,
                    handedness="Right",
                    confidence=0.9,
                    ts=time.monotonic(),
                )
                payload = json.dumps(message)
                for connection in list(clients):
                    try:
                        await connection.send(payload)
                    except Exception:
                        clients.discard(connection)
                await asyncio.sleep(emit_period_s)

        async with websockets.serve(handler, "0.0.0.0", WEBSOCKET_PORT):
            await pump()

    if __name__ == "__main__":
        try:
            asyncio.run(serve())
        except KeyboardInterrupt:
            pass
    """
)


@pytest.fixture()
def dummy_heartbeat_script(tmp_path: Path) -> Path:
    """Write the dummy heartbeat-speaking stage to a temp file and return its path."""
    script = tmp_path / "dummy_heartbeat_stage.py"
    script.write_text(_DUMMY_HEARTBEAT_STAGE)
    return script


@pytest.fixture()
def dummy_ws_pose_script(tmp_path: Path) -> Path:
    """Write the dummy WebSocket pose stage to a temp file and return its path."""
    script = tmp_path / "dummy_ws_pose_stage.py"
    script.write_text(_DUMMY_WS_POSE_STAGE)
    return script


# --------------------------------------------------------------------------------------------- #
# Helpers                                                                                        #
# --------------------------------------------------------------------------------------------- #
def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _subprocess_env() -> dict[str, str]:
    """Child env with the repo root on PYTHONPATH so ``import src`` works from a temp script."""
    env = dict(os.environ)
    repo_root = str(_repo_root())
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo_root + (os.pathsep + existing if existing else "")
    return env


def _patch_launchers_with_heartbeat_stages(
    monkeypatch: pytest.MonkeyPatch,
    supervisor: PipelineSupervisor,
    script: Path,
) -> None:
    """Make every stage spawn the dummy heartbeat stage (web stage stays heartbeat-free)."""
    repo_root = _repo_root()
    env = _subprocess_env()

    def make_argv(stage_name: str) -> list[str]:
        return [sys.executable, str(script), stage_name, str(DUMMY_HEARTBEAT_PERIOD_S)]

    def spawn(argv: list[str]) -> subprocess.Popen[bytes]:
        return subprocess.Popen(argv, cwd=str(repo_root), env=env)

    monkeypatch.setattr(supervisor, "_spawn", spawn)
    monkeypatch.setattr(supervisor, "_capture_argv", lambda: make_argv(sup.STAGE_CAPTURE))
    monkeypatch.setattr(supervisor, "_localizer_argv", lambda: make_argv(sup.STAGE_LOCALIZE))
    monkeypatch.setattr(supervisor, "_worker_argv", lambda: make_argv(sup.STAGE_INFER))


def _control_client(context: zmq.Context[zmq.Socket[bytes]]) -> zmq.Socket[bytes]:
    """Open a REQ client to the supervisor's control endpoint, like a real stage does."""
    socket: zmq.Socket[bytes] = context.socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, CONTROL_RECV_TIMEOUT_MS)
    socket.setsockopt(zmq.SNDTIMEO, CONTROL_RECV_TIMEOUT_MS)
    socket.connect(CONTROL_ENDPOINT)
    return socket


def _request_status(socket: zmq.Socket[bytes]) -> dict[str, object]:
    """Send a STATUS request and return the decoded payload, retrying past the slow-bind window."""
    deadline = time.monotonic() + CONTROL_DIAL_TIMEOUT_S
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            socket.send(encode_control_message(ControlCommand.STATUS))
            reply = socket.recv()
            _command, _stage, payload = decode_control_message(reply)
            return payload
        except zmq.ZMQError as exc:  # bind not ready yet -- recreate and retry
            last_error = exc
            socket.close(linger=0)
            socket = _control_client(zmq.Context.instance())
            time.sleep(POLL_INTERVAL_S)
    raise AssertionError(f"control STATUS never answered within timeout: {last_error}")


def _stages_of(payload: dict[str, object]) -> dict[str, dict[str, object]]:
    """Extract the per-stage liveness map from a STATUS payload, asserting its shape."""
    stages = payload.get("stages")
    assert isinstance(stages, dict), f"STATUS payload missing stages: {payload}"
    return stages


def _all_processes_exited(supervisor: PipelineSupervisor) -> bool:
    for name in supervisor._stage_order:
        process = supervisor._stages[name].process
        if process is not None and process.poll() is None:
            return False
    return True


def _wait_until(predicate: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(POLL_INTERVAL_S)
    return predicate()


# --------------------------------------------------------------------------------------------- #
# Control-plane + lifecycle (the green deliverable)                                              #
# --------------------------------------------------------------------------------------------- #
def test_control_plane_status_and_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
    dummy_heartbeat_script: Path,
) -> None:
    """STATUS over the control plane reports every launched stage as alive and heartbeating."""
    supervisor = PipelineSupervisor(onnx_path="unused.onnx", enable_web=False)
    _patch_launchers_with_heartbeat_stages(monkeypatch, supervisor, dummy_heartbeat_script)

    context = zmq.Context.instance()
    client = _control_client(context)
    try:
        supervisor.start()
        payload = _request_status(client)

        stages = _stages_of(payload)
        for stage_name in (sup.STAGE_CAPTURE, sup.STAGE_LOCALIZE, sup.STAGE_INFER):
            assert stage_name in stages, f"{stage_name} missing from STATUS: {stages}"
            assert stages[stage_name]["alive"] is True

        # Heartbeats must keep flowing: after a couple of periods the gap stays small.
        time.sleep(DUMMY_HEARTBEAT_PERIOD_S * 3)
        stages = _stages_of(_request_status(client))
        for stage_name in (sup.STAGE_CAPTURE, sup.STAGE_LOCALIZE, sup.STAGE_INFER):
            gap = stages[stage_name]["since_heartbeat_s"]
            assert isinstance(gap, (int, float))
            assert gap < sup.HEARTBEAT_TIMEOUT_S, f"{stage_name} heartbeat stale: {gap}s"
    finally:
        client.close(linger=0)
        supervisor.shutdown()


def test_graceful_shutdown_exits_all_stages(
    monkeypatch: pytest.MonkeyPatch,
    dummy_heartbeat_script: Path,
) -> None:
    """A STOP over the control plane makes every stage self-exit; no orphan process survives."""
    supervisor = PipelineSupervisor(onnx_path="unused.onnx", enable_web=False)
    _patch_launchers_with_heartbeat_stages(monkeypatch, supervisor, dummy_heartbeat_script)

    context = zmq.Context.instance()
    client = _control_client(context)
    try:
        supervisor.start()
        _request_status(client)  # confirm the pipeline is up before stopping
    finally:
        client.close(linger=0)

    # Drive shutdown through the control plane (request_stop -> STOP replied on next heartbeat).
    supervisor.shutdown()

    assert _wait_until(
        lambda: _all_processes_exited(supervisor), STAGE_EXIT_TIMEOUT_S
    ), "not all stages exited after graceful shutdown"
    for name in supervisor._stage_order:
        process = supervisor._stages[name].process
        assert process is None or process.poll() is not None, f"stage {name} orphaned"
    assert supervisor._control_socket is None, "control socket left open after shutdown"


def test_shutdown_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
    dummy_heartbeat_script: Path,
) -> None:
    """Calling shutdown twice is safe and leaves no live process."""
    supervisor = PipelineSupervisor(onnx_path="unused.onnx", enable_web=False)
    _patch_launchers_with_heartbeat_stages(monkeypatch, supervisor, dummy_heartbeat_script)
    supervisor.start()
    supervisor.shutdown()
    supervisor.shutdown()  # must not raise or relaunch anything
    assert _all_processes_exited(supervisor)


# --------------------------------------------------------------------------------------------- #
# Pinned WebSocket contract via a stub pose stage (real websockets, no mediapipe / no model)     #
# --------------------------------------------------------------------------------------------- #
def _receive_one_keypoint_message() -> dict[str, object]:
    """Connect a WS client to the stub pose stage and return the first decoded JSON payload."""

    async def _recv() -> dict[str, object]:
        import websockets

        uri = f"ws://{WS_HOST_LOCAL}:{WEBSOCKET_PORT}"
        deadline = time.monotonic() + WS_MESSAGE_TIMEOUT_S
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            try:
                async with websockets.connect(uri) as connection:
                    raw = await asyncio.wait_for(connection.recv(), timeout=WS_MESSAGE_TIMEOUT_S)
                    decoded = json.loads(raw)
                    assert isinstance(decoded, dict)
                    return decoded
            except (OSError, asyncio.TimeoutError) as exc:  # server not bound yet -- retry
                last_error = exc
                await asyncio.sleep(POLL_INTERVAL_S)
        raise AssertionError(f"no WebSocket message arrived within timeout: {last_error}")

    return asyncio.run(_recv())


def test_stub_pose_stage_emits_pinned_keypoint_payload(
    monkeypatch: pytest.MonkeyPatch,
    dummy_heartbeat_script: Path,
    dummy_ws_pose_script: Path,
) -> None:
    """The pinned ``{keypoints, handedness, confidence, ts}`` payload reaches a WebSocket client.

    The worker stage is replaced (via the monkeypatchable launch helper) by a stub that BINDs the
    WebSocket and emits the contract payload; capture/localizer are dummy heartbeat stages. This
    asserts the orchestrator-hosted WebSocket contract end to end with real ``websockets``.
    """
    supervisor = PipelineSupervisor(onnx_path="unused.onnx", enable_web=False)
    _patch_launchers_with_heartbeat_stages(monkeypatch, supervisor, dummy_heartbeat_script)

    repo_root = _repo_root()
    env = _subprocess_env()
    ws_argv = [
        sys.executable,
        str(dummy_ws_pose_script),
        str(EXPECTED_COORD_DIM),
        str(WS_STUB_EMIT_PERIOD_S),
    ]

    def launch_ws_worker() -> None:
        process = subprocess.Popen(ws_argv, cwd=str(repo_root), env=env)
        supervisor._stages[sup.STAGE_INFER] = sup.StageState(
            name=sup.STAGE_INFER, argv=ws_argv, process=process, monitored=False
        )
        if sup.STAGE_INFER not in supervisor._stage_order:
            supervisor._stage_order.append(sup.STAGE_INFER)

    monkeypatch.setattr(supervisor, "_launch_worker", launch_ws_worker)

    try:
        supervisor.start()
        message = _receive_one_keypoint_message()
    finally:
        supervisor.shutdown()

    assert set(message) >= {"keypoints", "handedness", "confidence", "ts"}, message
    keypoints = message["keypoints"]
    assert isinstance(keypoints, list)
    assert len(keypoints) == NUM_KEYPOINTS * EXPECTED_COORD_DIM, (
        f"expected {NUM_KEYPOINTS * EXPECTED_COORD_DIM} flat coords, got {len(keypoints)}"
    )
    assert message["handedness"] == "Right"
    assert message["confidence"] == pytest.approx(EXPECTED_CONFIDENCE)
    assert isinstance(message["ts"], (int, float))


# --------------------------------------------------------------------------------------------- #
# Documented source-bug coverage: the real worker cannot ingest a wire crop                      #
# --------------------------------------------------------------------------------------------- #
def test_real_worker_emits_from_wire_crop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A real PoseWorker should emit a keypoint payload for a published JPEG crop (it cannot).

    Drives the actual buggy method ``PoseWorker._process_crop_message`` with a genuine wire crop
    (exactly what the localizer publishes) and observes ``_emit``. Under the bug, inference fails
    internally and ``_emit`` is never called; once the worker decodes the JPEG, this xpasses.
    """
    import cv2
    import numpy as np

    from src.contracts import CROP_SIZE
    from src.export_onnx import build_dummy_model, export_to_onnx
    from src.inference.infer_server import PoseWorker
    from src.localize.hand_localizer import decode_crop_message, encode_crop_message

    model, config = build_dummy_model("cnn", coord_dim=EXPECTED_COORD_DIM, seq_len=None)
    onnx_path = tmp_path / "dummy_cnn.onnx"
    export_to_onnx(model, config, str(onnx_path))

    worker = PoseWorker(
        onnx_path=str(onnx_path),
        temporal=False,
        coord_dim=EXPECTED_COORD_DIM,
        enable_control=False,
    )
    worker.load_model()
    emitted: list[object] = []
    monkeypatch.setattr(worker, "_emit", emitted.append)

    crop = (np.random.rand(CROP_SIZE, CROP_SIZE, 3) * 255).astype(np.uint8)
    success, buffer = cv2.imencode(".jpg", crop)
    assert success
    parts = encode_crop_message(
        buffer.tobytes(), "Right", EXPECTED_CONFIDENCE, time.monotonic(), (0, 0, 128, 128), 640, 480
    )

    worker._process_crop_message(parts, decode_crop_message)
    assert emitted, "the worker emitted no keypoint payload for a valid wire crop"


# --------------------------------------------------------------------------------------------- #
# Argv construction: --arch -> recognizer onnx mapping and --hands -> localizer flag             #
# (pure assertions over the argv builders; no subprocess is launched)                            #
# --------------------------------------------------------------------------------------------- #
def test_resolve_recognizer_maps_arch_to_flag_and_path() -> None:
    """The pure resolver maps each --arch to the right recognizer flag + default onnx path."""
    cnn = PipelineSupervisor(onnx_path="pose.onnx", arch=sup.ARCH_CNN, enable_web=False)
    assert cnn._resolve_recognizer() == ("--gesture-onnx", sup.DEFAULT_STATIC_GESTURE_ONNX)

    gru = PipelineSupervisor(onnx_path="pose.onnx", arch=sup.ARCH_GRU, enable_web=False)
    assert gru._resolve_recognizer() == (
        "--dynamic-onnx",
        sup.DEFAULT_DYNAMIC_ONNX_BY_ARCH[sup.ARCH_GRU],
    )

    transformer = PipelineSupervisor(
        onnx_path="pose.onnx", arch=sup.ARCH_TRANSFORMER, enable_web=False
    )
    assert transformer._resolve_recognizer() == (
        "--dynamic-onnx",
        sup.DEFAULT_DYNAMIC_ONNX_BY_ARCH[sup.ARCH_TRANSFORMER],
    )


def test_resolve_recognizer_explicit_overrides_arch() -> None:
    """Explicit --gesture-onnx / --dynamic-onnx win over the --arch default."""
    static = PipelineSupervisor(
        onnx_path="pose.onnx",
        arch=sup.ARCH_GRU,
        gesture_onnx_path="explicit_static.onnx",
        enable_web=False,
    )
    assert static._resolve_recognizer() == ("--gesture-onnx", "explicit_static.onnx")

    dynamic = PipelineSupervisor(
        onnx_path="pose.onnx",
        arch=sup.ARCH_CNN,
        dynamic_onnx_path="explicit_dynamic.onnx",
        enable_web=False,
    )
    assert dynamic._resolve_recognizer() == ("--dynamic-onnx", "explicit_dynamic.onnx")


def test_worker_argv_attaches_existing_recognizer(tmp_path: Path) -> None:
    """When the resolved recognizer onnx exists, --worker argv carries its flag + path."""
    recognizer = tmp_path / "model.onnx"
    recognizer.write_bytes(b"stub")
    supervisor = PipelineSupervisor(
        onnx_path="pose.onnx",
        arch=sup.ARCH_GRU,
        dynamic_onnx_path=str(recognizer),
        dynamic_seq_len=8,
        enable_web=False,
    )
    argv = supervisor._worker_argv()
    assert "--onnx" in argv and "pose.onnx" in argv
    assert argv[argv.index("--dynamic-onnx") + 1] == str(recognizer)
    assert argv[argv.index("--dynamic-seq-len") + 1] == "8"


def test_worker_argv_skips_missing_recognizer() -> None:
    """A missing recognizer onnx is skipped (pose-only); no recognizer flag is emitted."""
    supervisor = PipelineSupervisor(
        onnx_path="pose.onnx",
        arch=sup.ARCH_TRANSFORMER,
        dynamic_onnx_path="definitely/missing/model.onnx",
        enable_web=False,
    )
    argv = supervisor._worker_argv()
    assert "--dynamic-onnx" not in argv
    assert "--gesture-onnx" not in argv
    assert argv[argv.index("--onnx") + 1] == "pose.onnx"


def test_worker_argv_cnn_attaches_static_gesture_when_present() -> None:
    """--arch cnn forwards --gesture-onnx when the default gesture_cnn model exists on disk."""
    supervisor = PipelineSupervisor(
        onnx_path="pose.onnx", arch=sup.ARCH_CNN, enable_web=False
    )
    argv = supervisor._worker_argv()
    if Path(sup.DEFAULT_STATIC_GESTURE_ONNX).is_file():
        assert argv[argv.index("--gesture-onnx") + 1] == sup.DEFAULT_STATIC_GESTURE_ONNX
    else:  # gated away when the checkpoint is absent
        assert "--gesture-onnx" not in argv


def test_worker_argv_no_interaction_flag() -> None:
    """--no-interaction is threaded into the worker argv when requested."""
    supervisor = PipelineSupervisor(
        onnx_path="pose.onnx", no_interaction=True, enable_web=False
    )
    assert "--no-interaction" in supervisor._worker_argv()


def test_worker_argv_threads_pose_provider_and_no_smoothing() -> None:
    """--pose-provider <name> and --no-smoothing are threaded into the worker argv."""
    supervisor = PipelineSupervisor(
        onnx_path="pose.onnx",
        pose_provider="mediapipe",
        no_smoothing=True,
        enable_web=False,
    )
    argv = supervisor._worker_argv()
    assert argv[argv.index("--pose-provider") + 1] == "mediapipe"
    assert "--no-smoothing" in argv


def test_worker_argv_defaults_pose_provider_cnn_no_smoothing_flag() -> None:
    """The default worker argv carries --pose-provider cnn and omits --no-smoothing."""
    supervisor = PipelineSupervisor(onnx_path="pose.onnx", enable_web=False)
    argv = supervisor._worker_argv()
    assert argv[argv.index("--pose-provider") + 1] == sup.DEFAULT_POSE_PROVIDER == "cnn"
    assert "--no-smoothing" not in argv


def test_localizer_argv_carries_hands_flag() -> None:
    """--hands is forwarded to the localizer subprocess argv for each choice."""
    for hands in sup.HANDS_CHOICES:
        supervisor = PipelineSupervisor(
            onnx_path="pose.onnx", hands=hands, enable_web=False
        )
        argv = supervisor._localizer_argv()
        assert argv[argv.index("--hands") + 1] == hands
