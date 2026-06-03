"""Pipeline supervisor (orchestrator) for the HOT3D hand-pose system.

This module owns the **control plane**. It launches the four data-plane stages as subprocesses in
the order the ``handgesture-orchestrate`` skill pins -- capture -> localizer -> pose worker -> web
front-end -- so each stage connects upstream before the next starts and no frames are dropped at
bring-up. It then BINDS a ZeroMQ ``REP`` control socket on :data:`~src.contracts.CONTROL_ENDPOINT`
(``tcp://127.0.0.1:5556``); every monitored stage CONNECTs a ``REQ`` socket to it and sends periodic
``HEARTBEAT`` envelopes (see the socket-topology docstring in ``src/contracts.py``).

Because the control socket is a ``REP`` (it can only *reply*, never push unsolicited), a STOP is not
broadcast directly: :meth:`PipelineSupervisor.request_stop` flips a stopping flag and the supervisor
then answers every stage's *next* ``HEARTBEAT`` with a ``STOP`` reply, which each stage honors via
its own ``_handle_control_reply`` (Lazy-Pirate REQ client). Stages that miss their heartbeat
deadline are restarted with exponential backoff. Graceful shutdown stops the supervisor threads,
joins (then terminates/kills as a fallback) any subprocess that has not self-exited over the control
plane, and closes the control socket so no orphan process or socket is left behind.

The web stage is a static ``python -m http.server`` rooted at ``src/web``; it has no heartbeat
client, so it is supervised by ``Popen.poll()`` liveness only and excluded from the heartbeat-miss
restart path.

Subprocess construction lives in small ``_launch_*`` helpers so the end-to-end test can monkeypatch
them to substitute synthetic / stub stages without standing up a real webcam, MediaPipe, or model.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from pathlib import Path

import zmq

from src.contracts import (
    CONTROL_ENDPOINT,
    WEBSOCKET_HOST,
    WEBSOCKET_PORT,
    ControlCommand,
    decode_control_message,
    encode_control_message,
)
from src.inference.pose_providers import (
    LIVE_PROVIDER_NAMES,
    PROVIDER_CNN,
    PROVIDER_MEDIAPIPE,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers)                                                            #
# --------------------------------------------------------------------------------------------- #
# Stage identifiers. These MUST match the ``stage`` field each stage process sends in its
# HEARTBEAT envelope (capture: "capture", localizer: "localize", worker: "infer"). The web stage
# runs ``python -m http.server`` and never sends a heartbeat, so it carries no protocol name.
STAGE_CAPTURE: str = "capture"
STAGE_LOCALIZE: str = "localize"
STAGE_INFER: str = "infer"
STAGE_WEB: str = "web"

# Module paths for the ``python -m`` Python stages.
MODULE_CAPTURE: str = "src.capture.gstreamer_capture"
MODULE_LOCALIZE: str = "src.localize.hand_localizer"
MODULE_INFER: str = "src.inference.infer_server"
MODULE_HTTP_SERVER: str = "http.server"

WORKER_PYTHON_ONNX: str = "python-onnx"
# The C++ ONNX-Runtime worker (src/inference_cpp/) replaces the Python worker's compute path and
# hosts the WebSocket itself. It SUBs the same crop endpoint, heartbeats stage "infer" on the same
# control endpoint, and accepts the same logical flags, so it is supervised identically.
WORKER_CPP_ONNX: str = "cpp-onnx"
WORKER_CHOICES: tuple[str, ...] = (WORKER_PYTHON_ONNX, WORKER_CPP_ONNX)
# Compiled C++ worker binary (Release build dir). Overridable via the OE_CPP_WORKER_BIN env var.
CPP_WORKER_BINARY_RELATIVE: str = "src/inference_cpp/build/inference_cpp_worker_main"
CPP_WORKER_BINARY_ENV: str = "OE_CPP_WORKER_BIN"
WEB_ROOT_RELATIVE: str = "src/web"

# Recognizer architecture selection. ``--arch`` picks which gesture recognizer the worker attaches:
# ``cnn`` is the STATIC per-frame gesture classifier (forwarded as ``--gesture-onnx``); ``gru`` and
# ``transformer`` are DYNAMIC temporal keypoint-sequence recognizers (sent as ``--dynamic-onnx``).
# The POSE model is always ``--onnx`` and is independent of this choice.
ARCH_CNN: str = "cnn"
ARCH_GRU: str = "gru"
ARCH_TRANSFORMER: str = "transformer"
ARCH_CHOICES: tuple[str, ...] = (ARCH_CNN, ARCH_GRU, ARCH_TRANSFORMER)
DEFAULT_ARCH: str = ARCH_CNN

# Default pose model (right-hand CNN). Overridable via ``--onnx``.
DEFAULT_POSE_ONNX: str = "checkpoints_rh/cnn/model.onnx"

# Per-arch default recognizer ONNX paths. ``cnn`` resolves to the STATIC gesture model; ``gru`` /
# ``transformer`` resolve to the DYNAMIC recognizer models. Explicit ``--gesture-onnx`` /
# ``--dynamic-onnx`` flags override these. A path is only attached if it actually exists on disk.
DEFAULT_STATIC_GESTURE_ONNX: str = "checkpoints/gesture_cnn/model.onnx"
DEFAULT_DYNAMIC_ONNX_BY_ARCH: dict[str, str] = {
    ARCH_GRU: "checkpoints/dynamic_gru/model.onnx",
    ARCH_TRANSFORMER: "checkpoints/dynamic_transformer/model.onnx",
}

# Hand-selection filter forwarded to the localizer subprocess (its ``--hands`` flag).
HANDS_RIGHT: str = "right"
HANDS_LEFT: str = "left"
HANDS_BOTH: str = "both"
HANDS_CHOICES: tuple[str, ...] = (HANDS_RIGHT, HANDS_LEFT, HANDS_BOTH)
DEFAULT_HANDS: str = HANDS_BOTH

# Live pose-source selection forwarded to the worker's ``--pose-provider`` flag. ``cnn`` is the
# inline ONNX path (the default); ``mediapipe`` swaps in a live provider that also
# carries per-joint depth. The provider names / default mirror ``src.inference.pose_providers`` so
# the strings are never re-typed.
POSE_PROVIDER_CHOICES: tuple[str, ...] = LIVE_PROVIDER_NAMES
DEFAULT_POSE_PROVIDER: str = PROVIDER_CNN

# Control-socket tuning.
CONTROL_POLL_TIMEOUT_MS: int = 200  # bound the REP poll so stop() is honored promptly
SOCKET_LINGER_MS: int = 0  # close sockets promptly on shutdown

# Heartbeat supervision. A monitored stage is considered dead if no HEARTBEAT arrives within
# HEARTBEAT_TIMEOUT_S. A freshly launched stage is given the same window before its first check by
# seeding ``last_heartbeat`` at launch time, so it has time to bind its sockets and start beating.
HEARTBEAT_TIMEOUT_S: float = 6.0
MONITOR_INTERVAL_S: float = 0.5

# Exponential backoff for restarting a stage that keeps failing.
RESTART_BACKOFF_BASE_S: float = 1.0
RESTART_BACKOFF_FACTOR: float = 2.0
RESTART_BACKOFF_MAX_S: float = 30.0
MAX_RESTART_ATTEMPTS: int = 5

# Graceful shutdown timing.
STOP_REPLY_WINDOW_S: float = 3.0  # how long to keep answering heartbeats with STOP before joining
SUBPROCESS_JOIN_TIMEOUT_S: float = 5.0
SUBPROCESS_TERM_TIMEOUT_S: float = 3.0
INTER_STAGE_LAUNCH_DELAY_S: float = 0.3  # let a stage bind before the downstream stage connects


# --------------------------------------------------------------------------------------------- #
# Stage bookkeeping                                                                              #
# --------------------------------------------------------------------------------------------- #
@dataclass
class StageState:
    """Mutable supervision state for a single launched stage.

    Attributes:
        name: the stage identifier (also the protocol ``stage`` field for monitored stages).
        argv: the full subprocess argument vector used to (re)launch the stage.
        process: the live :class:`subprocess.Popen`, or ``None`` before the first launch.
        monitored: whether the stage participates in heartbeat-miss supervision (the web stage
            does not -- it is supervised by process liveness only).
        last_heartbeat: monotonic time of the most recent HEARTBEAT (or launch, as a grace seed).
        restart_attempts: number of consecutive restarts performed for this stage.
    """

    name: str
    argv: list[str]
    process: subprocess.Popen[bytes] | None = None
    monitored: bool = True
    last_heartbeat: float = field(default_factory=time.monotonic)
    restart_attempts: int = 0


# --------------------------------------------------------------------------------------------- #
# Supervisor                                                                                     #
# --------------------------------------------------------------------------------------------- #
class PipelineSupervisor:
    """Launch, supervise, and gracefully stop the four-stage hand-pose pipeline.

    The supervisor BINDS the control-plane ``REP`` socket and owns the lifecycle of every stage
    subprocess. The control loop, the heartbeat monitor, and the launch helpers are deliberately
    small so the end-to-end test can drive them with synthetic / stub stages.
    """

    def __init__(
        self,
        *,
        worker: str = WORKER_PYTHON_ONNX,
        onnx_path: str | None = None,
        arch: str = DEFAULT_ARCH,
        gesture_onnx_path: str | None = None,
        dynamic_onnx_path: str | None = None,
        dynamic_seq_len: int | None = None,
        two_hand_onnx_path: str | None = None,
        no_interaction: bool = False,
        hands: str = DEFAULT_HANDS,
        pose_provider: str = DEFAULT_POSE_PROVIDER,
        no_smoothing: bool = False,
        temporal: bool = False,
        seq_len: int | None = None,
        coord_dim: int | None = None,
        test_source: bool = False,
        enable_web: bool = True,
        control_endpoint: str = CONTROL_ENDPOINT,
        python_executable: str = sys.executable,
    ) -> None:
        if worker not in WORKER_CHOICES:
            raise ValueError(f"worker must be one of {WORKER_CHOICES}, got {worker!r}")
        if arch not in ARCH_CHOICES:
            raise ValueError(f"arch must be one of {ARCH_CHOICES}, got {arch!r}")
        if hands not in HANDS_CHOICES:
            raise ValueError(f"hands must be one of {HANDS_CHOICES}, got {hands!r}")
        if pose_provider not in POSE_PROVIDER_CHOICES:
            raise ValueError(
                f"pose_provider must be one of {POSE_PROVIDER_CHOICES}, got {pose_provider!r}"
            )

        self._worker = worker
        self._onnx_path = onnx_path
        self._arch = arch
        self._gesture_onnx_path = gesture_onnx_path
        self._dynamic_onnx_path = dynamic_onnx_path
        self._dynamic_seq_len = dynamic_seq_len
        self._two_hand_onnx_path = two_hand_onnx_path
        self._no_interaction = no_interaction
        self._hands = hands
        self._pose_provider = pose_provider
        self._no_smoothing = no_smoothing
        self._temporal = temporal
        self._seq_len = seq_len
        self._coord_dim = coord_dim
        self._test_source = test_source
        self._enable_web = enable_web
        self._control_endpoint = control_endpoint
        self._python = python_executable

        self._context = zmq.Context.instance()
        self._control_socket: zmq.Socket[bytes] | None = None

        # Stage registry, in launch order. Populated by start().
        self._stages: dict[str, StageState] = {}
        self._stage_order: list[str] = []

        self._stop_lock = threading.Lock()
        self._stopping = False  # set when a STOP has been requested; gates heartbeat replies
        self._shutdown_complete = False
        self._control_thread: threading.Thread | None = None
        self._monitor_thread: threading.Thread | None = None
        self._threads_stop = threading.Event()

    # ----------------------------------------------------------------------------------------- #
    # Argument-vector construction (pure -- easy to assert in tests)                            #
    # ----------------------------------------------------------------------------------------- #
    def _capture_argv(self) -> list[str]:
        argv = [self._python, "-m", MODULE_CAPTURE]
        if self._test_source:
            argv.append("--test-source")
        return argv

    def _localizer_argv(self) -> list[str]:
        argv = [self._python, "-m", MODULE_LOCALIZE, "--hands", self._hands]
        # Hybrid path: the C++ worker can't run MediaPipe, so when it is selected with the mediapipe
        # provider the localizer forwards its already-computed MediaPipe landmarks on the crop wire.
        if self._worker == WORKER_CPP_ONNX and self._pose_provider == PROVIDER_MEDIAPIPE:
            argv.append("--emit-pose-landmarks")
        return argv

    def _resolve_recognizer(self) -> tuple[str, str] | None:
        """Resolve the recognizer flag + onnx path from ``--arch`` and explicit overrides (pure).

        Returns ``(flag, path)`` where ``flag`` is ``"--gesture-onnx"`` (static, ``cnn``) or
        ``"--dynamic-onnx"`` (dynamic, ``gru`` / ``transformer``), or ``None`` when no recognizer is
        selected. An explicit ``--gesture-onnx`` / ``--dynamic-onnx`` always wins over the per-arch
        default. Does **no** filesystem check; existence-gating happens in :meth:`_worker_argv`.
        """
        if self._gesture_onnx_path is not None:
            return "--gesture-onnx", self._gesture_onnx_path
        if self._dynamic_onnx_path is not None:
            return "--dynamic-onnx", self._dynamic_onnx_path
        if self._arch == ARCH_CNN:
            return "--gesture-onnx", DEFAULT_STATIC_GESTURE_ONNX
        return "--dynamic-onnx", DEFAULT_DYNAMIC_ONNX_BY_ARCH[self._arch]

    def _common_worker_flags(self) -> list[str]:
        """Logical worker flags shared by the Python and C++ workers (everything after ``--onnx``).

        Both workers accept the identical flag names, so the only thing that differs between them is
        the argv head (a ``python -m`` module vs. the compiled binary) and a few transport flags the
        C++ worker needs explicitly (added in :meth:`_worker_argv`).
        """
        flags: list[str] = ["--pose-provider", self._pose_provider]
        if self._no_smoothing:
            flags.append("--no-smoothing")
        if self._temporal:
            flags.append("--temporal")
        if self._seq_len is not None:
            flags += ["--seq-len", str(self._seq_len)]
        if self._coord_dim is not None:
            flags += ["--coord-dim", str(self._coord_dim)]

        recognizer = self._resolve_recognizer()
        if recognizer is not None:
            flag, path = recognizer
            if Path(path).is_file():
                flags += [flag, path]
            else:
                logger.warning(
                    "recognizer onnx %s missing for arch %s; running pose-only", path, self._arch
                )
        if self._dynamic_seq_len is not None:
            flags += ["--dynamic-seq-len", str(self._dynamic_seq_len)]
        # Learned two-hand interaction model is opt-in and existence-gated like the recognizer onnx:
        # only forwarded when the file is actually present, otherwise the worker keeps the
        # rule-based two-hand controller (its default).
        if self._two_hand_onnx_path is not None:
            if Path(self._two_hand_onnx_path).is_file():
                flags += ["--two-hand-onnx", self._two_hand_onnx_path]
            else:
                logger.warning(
                    "two-hand onnx %s missing; running with the rule-based two-hand controller",
                    self._two_hand_onnx_path,
                )
        if self._no_interaction:
            flags.append("--no-interaction")
        return flags

    def _cpp_worker_binary(self) -> str:
        """Resolve the compiled C++ worker binary path (env override -> repo-relative default)."""
        binary = os.environ.get(CPP_WORKER_BINARY_ENV, CPP_WORKER_BINARY_RELATIVE)
        if not Path(binary).is_file():
            raise FileNotFoundError(
                f"C++ worker binary not found at {binary!r}. Build it first:\n"
                "  cmake -S src/inference_cpp -B src/inference_cpp/build "
                "-DCMAKE_BUILD_TYPE=Release -DOE_SANITIZE=OFF -DBUILD_TESTING=OFF\n"
                "  cmake --build src/inference_cpp/build -j\n"
                f"or set {CPP_WORKER_BINARY_ENV} to its location."
            )
        return binary

    def _worker_argv(self) -> list[str]:
        if self._onnx_path is None:
            raise ValueError("a worker --onnx path is required to launch the pose worker")
        # --onnx is still required (the worker's cnn fallback path loads it); the live pose,
        # however, comes from --pose-provider when it is mediapipe.
        if self._worker == WORKER_CPP_ONNX:
            # The C++ worker hosts its own WebSocket and heartbeats the orchestrator, so it needs
            # the bind host/port and the (possibly non-default) control endpoint passed explicitly.
            argv = [self._cpp_worker_binary(), "--onnx", self._onnx_path]
            argv += self._common_worker_flags()
            argv += ["--control-endpoint", self._control_endpoint]
            argv += ["--ws-host", WEBSOCKET_HOST, "--ws-port", str(WEBSOCKET_PORT)]
            return argv
        argv = [self._python, "-m", MODULE_INFER, "--onnx", self._onnx_path]
        argv += self._common_worker_flags()
        return argv

    def _web_argv(self) -> list[str]:
        # python -m http.server --directory <web root> <port>
        from src.contracts import WEB_PAGE_PORT

        return [
            self._python,
            "-m",
            MODULE_HTTP_SERVER,
            "--directory",
            WEB_ROOT_RELATIVE,
            str(WEB_PAGE_PORT),
        ]

    # ----------------------------------------------------------------------------------------- #
    # Launch helpers (monkeypatch targets for the e2e test)                                     #
    # ----------------------------------------------------------------------------------------- #
    def _spawn(self, argv: list[str]) -> subprocess.Popen[bytes]:
        """Spawn one subprocess. Isolated so the e2e test can monkeypatch process creation."""
        logger.info("launching: %s", " ".join(argv))
        return subprocess.Popen(argv)

    def _launch_stage(self, name: str, argv: list[str], *, monitored: bool) -> None:
        """Spawn a stage and register / refresh its supervision state."""
        process = self._spawn(argv)
        state = self._stages.get(name)
        now = time.monotonic()
        if state is None:
            state = StageState(name=name, argv=argv, process=process, monitored=monitored)
            self._stages[name] = state
            self._stage_order.append(name)
        else:
            state.argv = argv
            state.process = process
        state.last_heartbeat = now
        logger.info("stage %s started (pid %s)", name, process.pid)

    def _launch_capture(self) -> None:
        self._launch_stage(STAGE_CAPTURE, self._capture_argv(), monitored=True)

    def _launch_localizer(self) -> None:
        self._launch_stage(STAGE_LOCALIZE, self._localizer_argv(), monitored=True)

    def _launch_worker(self) -> None:
        self._launch_stage(STAGE_INFER, self._worker_argv(), monitored=True)

    def _launch_web(self) -> None:
        self._launch_stage(STAGE_WEB, self._web_argv(), monitored=False)

    # ----------------------------------------------------------------------------------------- #
    # Lifecycle                                                                                  #
    # ----------------------------------------------------------------------------------------- #
    def start(self) -> None:
        """Bind the control socket, launch all stages in order, and start the supervisor threads.

        Non-blocking: returns once every stage has been launched and the control + monitor threads
        are running. Call :meth:`wait` to block until shutdown, or :meth:`request_stop` to stop.
        """
        self._bind_control_socket()
        self._start_control_thread()

        # Launch order is load-bearing: each stage binds/connects upstream before the next starts.
        self._launch_capture()
        time.sleep(INTER_STAGE_LAUNCH_DELAY_S)
        self._launch_localizer()
        time.sleep(INTER_STAGE_LAUNCH_DELAY_S)
        self._launch_worker()
        time.sleep(INTER_STAGE_LAUNCH_DELAY_S)
        if self._enable_web:
            self._launch_web()

        self._start_monitor_thread()
        logger.info("pipeline up: %s", ", ".join(self._stage_order))

    def _bind_control_socket(self) -> None:
        socket = self._context.socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, SOCKET_LINGER_MS)
        socket.bind(self._control_endpoint)
        self._control_socket = socket
        logger.info("control REP bound on %s", self._control_endpoint)

    def _start_control_thread(self) -> None:
        self._control_thread = threading.Thread(
            target=self._control_loop, name="supervisor-control", daemon=True
        )
        self._control_thread.start()

    def _start_monitor_thread(self) -> None:
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, name="supervisor-monitor", daemon=True
        )
        self._monitor_thread.start()

    # ----------------------------------------------------------------------------------------- #
    # Control plane (REP): answer START / STOP / STATUS / HEARTBEAT                              #
    # ----------------------------------------------------------------------------------------- #
    def _control_loop(self) -> None:
        """Serve the REP control socket until the supervisor threads are told to stop."""
        socket = self._control_socket
        if socket is None:
            raise RuntimeError("control loop started without a bound socket")
        poller = zmq.Poller()
        poller.register(socket, zmq.POLLIN)

        while not self._threads_stop.is_set():
            try:
                events = dict(poller.poll(CONTROL_POLL_TIMEOUT_MS))
            except zmq.ZMQError as exc:  # socket closed during shutdown -- benign
                logger.debug("control poll failed (likely shutting down): %s", exc)
                break
            if socket not in events:
                continue
            try:
                raw = socket.recv()
            except zmq.ZMQError as exc:
                logger.debug("control recv failed (likely shutting down): %s", exc)
                break
            reply = self._handle_control_request(raw)
            try:
                socket.send(reply)
            except zmq.ZMQError as exc:
                logger.debug("control send failed (likely shutting down): %s", exc)
                break

    def _handle_control_request(self, raw: bytes) -> bytes:
        """Build the REP reply for one inbound control envelope.

        A pending STOP overrides everything: any HEARTBEAT or STATUS received while stopping is
        answered with STOP so the stage self-terminates on its next poll.
        """
        try:
            command, stage, _payload = decode_control_message(raw)
        except ValueError as exc:
            logger.debug("ignoring malformed control request: %s", exc)
            return encode_control_message(ControlCommand.STATUS, stage="", payload={"ok": False})

        if command == ControlCommand.HEARTBEAT:
            self._record_heartbeat(stage)
            if self._stopping:
                logger.info("replying STOP to %s heartbeat (shutdown in progress)", stage or "?")
                return encode_control_message(ControlCommand.STOP, stage=stage)
            return encode_control_message(ControlCommand.STATUS, stage=stage, payload={"ok": True})

        if command == ControlCommand.STOP:
            self.request_stop()
            return encode_control_message(ControlCommand.STOP, stage=stage)

        if command == ControlCommand.STATUS:
            return encode_control_message(
                ControlCommand.STATUS, stage=stage, payload=self.status_payload()
            )

        if command == ControlCommand.START:
            return encode_control_message(ControlCommand.STATUS, stage=stage, payload={"ok": True})

        return encode_control_message(ControlCommand.STATUS, stage="", payload={"ok": False})

    def _record_heartbeat(self, stage: str) -> None:
        state = self._stages.get(stage)
        if state is not None:
            state.last_heartbeat = time.monotonic()

    def status_payload(self) -> dict[str, object]:
        """Return a JSON-serializable snapshot of every stage's liveness for STATUS replies."""
        now = time.monotonic()
        stages: dict[str, object] = {}
        for name in self._stage_order:
            state = self._stages[name]
            process = state.process
            stages[name] = {
                "alive": process is not None and process.poll() is None,
                "monitored": state.monitored,
                "since_heartbeat_s": round(now - state.last_heartbeat, 3),
                "restart_attempts": state.restart_attempts,
            }
        return {"stopping": self._stopping, "stages": stages}

    # ----------------------------------------------------------------------------------------- #
    # Heartbeat monitor: restart a missed-heartbeat stage with exponential backoff               #
    # ----------------------------------------------------------------------------------------- #
    def _monitor_loop(self) -> None:
        """Restart any monitored stage that has missed its heartbeat deadline."""
        while not self._threads_stop.wait(MONITOR_INTERVAL_S):
            if self._stopping:
                continue
            now = time.monotonic()
            for name in list(self._stage_order):
                state = self._stages[name]
                if not state.monitored:
                    continue
                if now - state.last_heartbeat <= HEARTBEAT_TIMEOUT_S:
                    continue
                self._handle_missed_heartbeat(state)

    def _handle_missed_heartbeat(self, state: StageState) -> None:
        """Restart a stage that missed its heartbeat, backing off on repeated failures."""
        if state.restart_attempts >= MAX_RESTART_ATTEMPTS:
            logger.error(
                "stage %s exceeded %d restart attempts; giving up",
                state.name,
                MAX_RESTART_ATTEMPTS,
            )
            state.monitored = False
            return

        backoff = min(
            RESTART_BACKOFF_BASE_S * (RESTART_BACKOFF_FACTOR**state.restart_attempts),
            RESTART_BACKOFF_MAX_S,
        )
        logger.warning(
            "stage %s missed heartbeat; restarting (attempt %d) after %.1fs backoff",
            state.name,
            state.restart_attempts + 1,
            backoff,
        )
        self._terminate_process(state)
        if self._threads_stop.wait(backoff):
            return  # shutdown started during backoff
        state.restart_attempts += 1
        self._launch_stage(state.name, state.argv, monitored=True)

    # ----------------------------------------------------------------------------------------- #
    # Graceful shutdown                                                                          #
    # ----------------------------------------------------------------------------------------- #
    def request_stop(self) -> None:
        """Flag a STOP so the control loop answers the next heartbeats with STOP. Idempotent."""
        with self._stop_lock:
            if self._stopping:
                return
            self._stopping = True
        logger.info("STOP requested; will answer pending heartbeats with STOP")

    def shutdown(self) -> None:
        """Perform a full graceful shutdown: STOP the stages, join/terminate, close sockets.

        Idempotent. Safe to call from a signal handler or after :meth:`request_stop`.
        """
        with self._stop_lock:
            if self._shutdown_complete:
                return
        self.request_stop()

        # Keep the control loop alive briefly so it can answer each stage's next HEARTBEAT with
        # STOP, letting stages self-terminate over the control plane rather than via a hard kill.
        deadline = time.monotonic() + STOP_REPLY_WINDOW_S
        while time.monotonic() < deadline:
            if self._all_stages_exited():
                break
            time.sleep(MONITOR_INTERVAL_S)

        self._threads_stop.set()
        self._join_supervisor_threads()
        self._terminate_remaining_processes()
        self._close_sockets()

        with self._stop_lock:
            self._shutdown_complete = True
        logger.info("shutdown complete; no orphan processes or sockets remain")

    def _all_stages_exited(self) -> bool:
        for name in self._stage_order:
            process = self._stages[name].process
            if process is not None and process.poll() is None:
                return False
        return True

    def _join_supervisor_threads(self) -> None:
        for thread in (self._control_thread, self._monitor_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=SUBPROCESS_JOIN_TIMEOUT_S)

    def _terminate_remaining_processes(self) -> None:
        """Join each stage; terminate/kill any that did not self-exit over the control plane."""
        for name in self._stage_order:
            self._terminate_process(self._stages[name])

    def _terminate_process(self, state: StageState) -> None:
        process = state.process
        if process is None:
            return
        if process.poll() is not None:
            state.process = None
            return
        try:
            process.wait(timeout=SUBPROCESS_JOIN_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            logger.warning("stage %s did not exit gracefully; terminating", state.name)
            process.terminate()
            try:
                process.wait(timeout=SUBPROCESS_TERM_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                logger.error("stage %s ignored SIGTERM; killing", state.name)
                process.kill()
                process.wait(timeout=SUBPROCESS_TERM_TIMEOUT_S)
        state.process = None

    def _close_sockets(self) -> None:
        if self._control_socket is not None:
            self._control_socket.close(linger=SOCKET_LINGER_MS)
            self._control_socket = None

    # ----------------------------------------------------------------------------------------- #
    # Blocking wait                                                                              #
    # ----------------------------------------------------------------------------------------- #
    def wait(self) -> None:
        """Block until a STOP is requested (then perform a graceful shutdown)."""
        try:
            while not self._stopping:
                time.sleep(MONITOR_INTERVAL_S)
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt; shutting down")
        finally:
            self.shutdown()


# --------------------------------------------------------------------------------------------- #
# Entry point                                                                                   #
# --------------------------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the supervisor."""
    parser = argparse.ArgumentParser(
        description="Supervise the live HOT3D hand-pose pipeline (capture/localizer/worker/web)."
    )
    parser.add_argument(
        "--worker",
        choices=list(WORKER_CHOICES),
        default=WORKER_PYTHON_ONNX,
        help="pose-worker implementation to launch",
    )
    parser.add_argument(
        "--onnx",
        default=DEFAULT_POSE_ONNX,
        help="path to the exported pose .onnx the worker loads",
    )
    parser.add_argument(
        "--arch",
        choices=ARCH_CHOICES,
        default=DEFAULT_ARCH,
        help=(
            "recognizer architecture: cnn (static gesture_cnn), gru / transformer "
            "(dynamic keypoint-sequence). Resolves the recognizer onnx unless overridden by "
            "--gesture-onnx / --dynamic-onnx; skipped with a warning if the file is missing"
        ),
    )
    parser.add_argument(
        "--hands",
        choices=HANDS_CHOICES,
        default=DEFAULT_HANDS,
        help="which hand(s) the localizer keeps (right/left/both); forwarded to the localizer",
    )
    parser.add_argument(
        "--gesture-onnx",
        help="explicit static gesture-classifier .onnx (overrides --arch cnn default)",
    )
    parser.add_argument(
        "--dynamic-onnx",
        help="explicit dynamic recognizer .onnx (overrides --arch gru/transformer default)",
    )
    parser.add_argument(
        "--dynamic-seq-len",
        type=int,
        help="keypoint-clip length forwarded to the worker's dynamic recognizer",
    )
    parser.add_argument(
        "--two-hand-onnx",
        help=(
            "optional learned two-hand interaction .onnx forwarded to the worker; only attached if "
            "the file exists, else the worker keeps its default rule-based two-hand controller"
        ),
    )
    parser.add_argument(
        "--no-interaction",
        action="store_true",
        help="disable the worker's rule-based pinch/zoom/swipe interaction detector",
    )
    parser.add_argument(
        "--pose-provider",
        choices=POSE_PROVIDER_CHOICES,
        default=DEFAULT_POSE_PROVIDER,
        help=(
            "live pose source forwarded to the worker: cnn (default, inline ONNX path) or "
            "mediapipe (the latter also supplies per-joint depth for 3D pinch)"
        ),
    )
    parser.add_argument(
        "--no-smoothing",
        action="store_true",
        help="disable the worker's per-hand One-Euro temporal keypoint smoothing (on by default)",
    )
    parser.add_argument(
        "--temporal",
        action="store_true",
        help="force the pose worker into temporal (clip) mode",
    )
    parser.add_argument(
        "--seq-len", type=int, help="temporal clip length forwarded to the worker"
    )
    parser.add_argument(
        "--coord-dim", type=int, help="keypoint coordinate dim D forwarded to the worker"
    )
    parser.add_argument(
        "--test-source",
        action="store_true",
        help="run capture with videotestsrc instead of a real webcam (passed through)",
    )
    parser.add_argument(
        "--no-web",
        action="store_true",
        help="do not launch the static web front-end server",
    )
    return parser.parse_args(argv)


# --------------------------------------------------------------------------------------------- #
# CUDA runtime library path repair                                                              #
# --------------------------------------------------------------------------------------------- #
# The dynamic linker reads LD_LIBRARY_PATH at exec time, so the supervisor must augment it BEFORE
# any child stage is spawned (children inherit the supervisor's environment). The infer stage pulls
# in torch (CUDA) and onnxruntime's CUDA EP; on this host the system's stale
# ``/usr/lib/x86_64-linux-gnu/libcudart.so.12`` shadows the newer pip-installed CUDA runtime and
# breaks GPU init. Prepending the pip ``nvidia/*/lib`` dirs makes the linker resolve the correct
# (newer) libcudart / cudnn / cublas / cufft etc. first.
def _cuda_runtime_lib_dirs() -> list[str]:
    """Return the pip-installed ``nvidia/*/lib`` dirs, or ``[]`` if ``nvidia`` is not importable.

    Locates the ``nvidia`` namespace package via :func:`importlib.util.find_spec` and globs each
    subpackage ``lib`` directory (cuda_runtime, cudnn, cublas, cufft, ...) so both torch and the
    onnxruntime CUDA EP can resolve every CUDA shared object they need -- not just ``libcudart``.
    Returns an empty list (caller leaves the environment unchanged) when the package is absent.
    """
    try:
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError):
        return []
    if spec is None or spec.submodule_search_locations is None:
        return []
    dirs: list[str] = []
    for root in spec.submodule_search_locations:
        dirs.extend(sorted(str(p) for p in Path(root).glob("*/lib") if p.is_dir()))
    return dirs


def _augment_ld_library_path(env: MutableMapping[str, str]) -> None:
    """Prepend the pip CUDA ``nvidia/*/lib`` dirs to ``env['LD_LIBRARY_PATH']`` in place.

    Existing entries are preserved after the prepended dirs. No-op (leaves ``env`` unchanged) when
    no CUDA lib dirs are found. Uses :data:`os.pathsep` and avoids producing an empty path
    component (an empty entry would make the linker search the current working directory).
    """
    cuda_dirs = _cuda_runtime_lib_dirs()
    if not cuda_dirs:
        return
    prefix = os.pathsep.join(cuda_dirs)
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{prefix}{os.pathsep}{existing}" if existing else prefix
    logger.info("prepended CUDA runtime lib dirs to LD_LIBRARY_PATH: %s", prefix)


def main(argv: list[str] | None = None) -> int:
    """Run the supervisor from the command line: bring the pipeline up and block until STOP."""
    import signal
    from types import FrameType

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Repair LD_LIBRARY_PATH on os.environ BEFORE any stage is spawned: children inherit it, and the
    # dynamic linker reads it at exec time, so the infer stage (torch/onnxruntime CUDA) loads the
    # correct pip CUDA runtime instead of the system's shadowing libcudart.
    _augment_ld_library_path(os.environ)
    args = parse_args(argv)
    supervisor = PipelineSupervisor(
        worker=args.worker,
        onnx_path=args.onnx,
        arch=args.arch,
        gesture_onnx_path=args.gesture_onnx,
        dynamic_onnx_path=args.dynamic_onnx,
        dynamic_seq_len=args.dynamic_seq_len,
        two_hand_onnx_path=args.two_hand_onnx,
        no_interaction=args.no_interaction,
        hands=args.hands,
        pose_provider=args.pose_provider,
        no_smoothing=args.no_smoothing,
        temporal=args.temporal,
        seq_len=args.seq_len,
        coord_dim=args.coord_dim,
        test_source=args.test_source,
        enable_web=not args.no_web,
    )

    def _handle_signal(signum: int, _frame: FrameType | None) -> None:
        logger.info("received signal %s; requesting stop", signum)
        supervisor.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    supervisor.start()
    supervisor.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
