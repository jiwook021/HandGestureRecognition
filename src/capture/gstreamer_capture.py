"""GStreamer V4L2 webcam capture process for the HOT3D hand-pose pipeline.

This is the head of the data plane. It grabs frames from ``/dev/video0`` with GStreamer,
encodes each one to JPEG, stamps it with a monotonic timestamp, and publishes it as a
multipart ZeroMQ ``PUB`` message on :data:`~src.contracts.CAPTURE_PUB_ENDPOINT` (which this
process BINDS — see the socket-topology docstring in ``src/contracts.py``). The MediaPipe
localizer SUBscribes to that endpoint.

A separate heartbeat thread runs an optional, robust control-plane ``REQ`` client to
:data:`~src.contracts.CONTROL_ENDPOINT` so the orchestrator can supervise this stage: it sends
``HEARTBEAT`` periodically and honors a ``STOP`` reply. If no orchestrator is bound, the
heartbeat times out and recreates its socket (Lazy Pirate) — an absent orchestrator never wedges
or kills capture.

Wire format (shared with the localizer + tests via :func:`encode_frame_message` /
:func:`decode_frame_message`)::

    part 0: 8-byte big-endian IEEE-754 double  -> monotonic capture timestamp (seconds)
    part 1: JPEG-encoded frame bytes

``gi`` / ``Gst`` are imported lazily inside :class:`FrameCapture` so this module imports cleanly
without GStreamer installed; the pure helpers above carry no GStreamer dependency.
"""

from __future__ import annotations

import argparse
import logging
import signal
import struct
import threading
import time
from types import FrameType
from typing import TYPE_CHECKING

import zmq

from src.contracts import (
    CAPTURE_PUB_ENDPOINT,
    CONTROL_ENDPOINT,
    ControlCommand,
    decode_control_message,
    encode_control_message,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    from gi.repository import Gst

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers)                                                            #
# --------------------------------------------------------------------------------------------- #
DEFAULT_DEVICE: str = "/dev/video0"
DEFAULT_WIDTH: int = 640
DEFAULT_HEIGHT: int = 480
DEFAULT_FPS: int = 30
DEFAULT_JPEG_QUALITY: int = 85  # jpegenc "quality" property
JPEG_QUALITY_MIN: int = 0
JPEG_QUALITY_MAX: int = 100

STAGE_NAME: str = "capture"
TIMESTAMP_STRUCT_FORMAT: str = "!d"  # big-endian IEEE-754 double
FRAME_MESSAGE_PART_COUNT: int = 2

GST_VERSION: str = "1.0"
SOCKET_LINGER_MS: int = 0  # close promptly on stop()
HEARTBEAT_PERIOD_S: float = 2.0
HEARTBEAT_RECV_TIMEOUT_MS: int = 1000
APPSINK_MAX_BUFFERS: int = 2  # drop stale frames; favour latency over completeness


# --------------------------------------------------------------------------------------------- #
# Pure wire-format helpers (no gi/Gst dependency — imported by the localizer and the tests)     #
# --------------------------------------------------------------------------------------------- #
def encode_frame_message(jpeg_bytes: bytes, timestamp: float) -> list[bytes]:
    """Encode a JPEG frame and its timestamp into a multipart ZMQ message.

    Args:
        jpeg_bytes: the JPEG-encoded frame payload.
        timestamp: monotonic capture time in seconds.

    Returns:
        A two-part message ``[timestamp_bytes, jpeg_bytes]`` ready for ``send_multipart``.
    """
    timestamp_bytes = struct.pack(TIMESTAMP_STRUCT_FORMAT, timestamp)
    return [timestamp_bytes, jpeg_bytes]


def decode_frame_message(parts: list[bytes]) -> tuple[bytes, float]:
    """Decode a multipart frame message produced by :func:`encode_frame_message`.

    Args:
        parts: the multipart message ``[timestamp_bytes, jpeg_bytes]``.

    Returns:
        ``(jpeg_bytes, timestamp)``.

    Raises:
        ValueError: if the message does not have exactly two parts or the timestamp is malformed.
    """
    if len(parts) != FRAME_MESSAGE_PART_COUNT:
        raise ValueError(
            f"frame message must have {FRAME_MESSAGE_PART_COUNT} parts, got {len(parts)}"
        )
    timestamp_bytes, jpeg_bytes = parts
    try:
        (timestamp,) = struct.unpack(TIMESTAMP_STRUCT_FORMAT, timestamp_bytes)
    except struct.error as exc:
        raise ValueError(f"malformed frame timestamp: {timestamp_bytes!r}") from exc
    return jpeg_bytes, float(timestamp)


# --------------------------------------------------------------------------------------------- #
# Capture process                                                                               #
# --------------------------------------------------------------------------------------------- #
class FrameCapture:
    """Capture JPEG frames via GStreamer and publish them on the capture PUB endpoint.

    Sockets are single-thread-owned: the GStreamer streaming thread owns the PUB socket (it is
    the only thread that calls the ``new-sample`` callback) and the heartbeat thread owns the REQ
    socket. Only the shared :class:`zmq.Context` crosses threads, which is safe.
    """

    def __init__(
        self,
        device: str = DEFAULT_DEVICE,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        fps: int = DEFAULT_FPS,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        *,
        use_test_source: bool = False,
        pub_endpoint: str = CAPTURE_PUB_ENDPOINT,
        control_endpoint: str = CONTROL_ENDPOINT,
        enable_control: bool = True,
    ) -> None:
        if not JPEG_QUALITY_MIN <= jpeg_quality <= JPEG_QUALITY_MAX:
            raise ValueError(
                f"jpeg_quality must be in [{JPEG_QUALITY_MIN}, {JPEG_QUALITY_MAX}], "
                f"got {jpeg_quality}"
            )
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError(f"width/height/fps must be positive, got {width}x{height}@{fps}")

        self._device = device
        self._width = width
        self._height = height
        self._fps = fps
        self._jpeg_quality = jpeg_quality
        self._use_test_source = use_test_source
        self._pub_endpoint = pub_endpoint
        self._control_endpoint = control_endpoint
        self._enable_control = enable_control

        self._context = zmq.Context.instance()
        self._pub_socket: zmq.Socket | None = None

        self._pipeline: Gst.Pipeline | None = None
        self._loop: object | None = None  # GLib.MainLoop, typed loosely to avoid a gi import

        self._stop_lock = threading.Lock()
        self._stopping = False
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_stop = threading.Event()

    # ----------------------------------------------------------------------------------------- #
    # Pipeline construction                                                                      #
    # ----------------------------------------------------------------------------------------- #
    def _build_pipeline_description(self) -> str:
        """Assemble the GStreamer pipeline string for the configured source."""
        caps = f"video/x-raw,width={self._width},height={self._height},framerate={self._fps}/1"
        if self._use_test_source:
            source = "videotestsrc is-live=true"
        else:
            source = f"v4l2src device={self._device}"
        # videoconvert/videoscale guarantee jpegenc receives a format it can negotiate.
        return (
            f"{source} ! videoconvert ! videoscale ! {caps} ! "
            f"jpegenc quality={self._jpeg_quality} ! "
            f"appsink name=sink emit-signals=true max-buffers={APPSINK_MAX_BUFFERS} drop=true"
        )

    def _on_new_sample(self, sink: object) -> int:
        """GStreamer ``new-sample`` callback: pull a JPEG buffer and publish it.

        Runs on the GStreamer streaming thread, which is the sole owner of the PUB socket.
        """
        from gi.repository import Gst  # lazy import — local to the running pipeline

        sample = sink.emit("pull-sample")
        if sample is None:
            return int(Gst.FlowReturn.OK)

        buffer = sample.get_buffer()
        success, map_info = buffer.map(Gst.MapFlags.READ)
        if not success:
            logger.warning("failed to map GStreamer buffer; dropping frame")
            return int(Gst.FlowReturn.OK)
        try:
            jpeg_bytes = bytes(map_info.data)
        finally:
            buffer.unmap(map_info)

        self._publish_frame(jpeg_bytes)
        return int(Gst.FlowReturn.OK)

    def _publish_frame(self, jpeg_bytes: bytes) -> None:
        """Publish one JPEG frame with a monotonic timestamp on the PUB socket."""
        socket = self._pub_socket
        if socket is None:
            return
        message = encode_frame_message(jpeg_bytes, time.monotonic())
        try:
            socket.send_multipart(message, flags=zmq.DONTWAIT)
        except zmq.Again:
            logger.debug("PUB high-water mark reached; dropping frame")
        except zmq.ZMQError as exc:  # socket closed during shutdown — benign
            logger.debug("PUB send failed (likely shutting down): %s", exc)

    # ----------------------------------------------------------------------------------------- #
    # Lifecycle                                                                                  #
    # ----------------------------------------------------------------------------------------- #
    def start(self) -> None:
        """Build the pipeline, bind the PUB socket, and run the GStreamer main loop (blocking).

        Blocks until :meth:`stop` is called (from a signal handler or the heartbeat thread).
        """
        import gi

        gi.require_version("Gst", GST_VERSION)
        from gi.repository import GLib, Gst

        Gst.init(None)

        self._pub_socket = self._context.socket(zmq.PUB)
        self._pub_socket.setsockopt(zmq.LINGER, SOCKET_LINGER_MS)
        self._pub_socket.bind(self._pub_endpoint)
        logger.info("capture PUB bound on %s", self._pub_endpoint)

        description = self._build_pipeline_description()
        logger.info("launching pipeline: %s", description)
        pipeline = Gst.parse_launch(description)
        if not isinstance(pipeline, Gst.Pipeline):
            raise RuntimeError(f"parse_launch did not yield a pipeline: {description!r}")
        self._pipeline = pipeline

        sink = pipeline.get_by_name("sink")
        if sink is None:
            raise RuntimeError("appsink 'sink' not found in pipeline")
        sink.connect("new-sample", self._on_new_sample)

        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)

        if self._enable_control:
            self._start_heartbeat()

        self._loop = GLib.MainLoop()
        # GLib.MainLoop.run() blocks the interpreter, so a plain signal handler can be delayed;
        # register SIGINT/SIGTERM directly with GLib so Ctrl-C stops the loop promptly.
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, self._on_glib_signal)
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, self._on_glib_signal)
        pipeline.set_state(Gst.State.PLAYING)
        logger.info("capture running; press Ctrl-C to stop")
        try:
            self._loop.run()
        finally:
            self.stop()

    def _on_glib_signal(self) -> bool:
        """GLib unix-signal callback: stop the loop promptly. Returns ``False`` to deregister."""
        logger.info("received signal via GLib; shutting down")
        self.stop()
        return False

    def _on_bus_message(self, _bus: object, message: object) -> None:
        """Handle GStreamer error / EOS bus messages by stopping the pipeline."""
        from gi.repository import Gst

        message_type = message.type
        if message_type == Gst.MessageType.EOS:
            logger.info("end-of-stream received; stopping")
            self.stop()
        elif message_type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            logger.error("GStreamer error: %s (%s)", error, debug)
            self.stop()

    def stop(self) -> None:
        """Stop the pipeline, end the heartbeat, and close sockets promptly. Idempotent."""
        with self._stop_lock:
            if self._stopping:
                return
            self._stopping = True

        logger.info("stopping capture")
        self._heartbeat_stop.set()

        if self._pipeline is not None:
            from gi.repository import Gst

            self._pipeline.set_state(Gst.State.NULL)
            self._pipeline = None

        loop = self._loop
        if loop is not None and getattr(loop, "is_running", lambda: False)():
            loop.quit()

        if (
            self._heartbeat_thread is not None
            and self._heartbeat_thread.is_alive()
            and threading.current_thread() is not self._heartbeat_thread
        ):
            self._heartbeat_thread.join(timeout=HEARTBEAT_PERIOD_S + 1.0)

        if self._pub_socket is not None:
            self._pub_socket.close(linger=SOCKET_LINGER_MS)
            self._pub_socket = None
        logger.info("capture stopped")

    # ----------------------------------------------------------------------------------------- #
    # Control / heartbeat (optional, robust Lazy-Pirate REQ client)                             #
    # ----------------------------------------------------------------------------------------- #
    def _start_heartbeat(self) -> None:
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, name="capture-heartbeat", daemon=True
        )
        self._heartbeat_thread.start()

    def _open_req_socket(self) -> zmq.Socket:
        socket = self._context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, SOCKET_LINGER_MS)
        socket.setsockopt(zmq.RCVTIMEO, HEARTBEAT_RECV_TIMEOUT_MS)
        socket.connect(self._control_endpoint)
        return socket

    def _heartbeat_loop(self) -> None:
        """Send HEARTBEAT to the orchestrator and honor STOP, surviving an absent orchestrator.

        Lazy Pirate: REQ is strict send→recv lockstep, so on a recv timeout we discard and
        recreate the socket rather than wedge it. Owns the REQ socket exclusively.
        """
        socket = self._open_req_socket()
        heartbeat = encode_control_message(ControlCommand.HEARTBEAT, stage=STAGE_NAME)
        try:
            while not self._heartbeat_stop.wait(HEARTBEAT_PERIOD_S):
                try:
                    socket.send(heartbeat)
                    reply = socket.recv()
                except zmq.ZMQError as exc:
                    logger.debug("heartbeat send/recv failed; recreating socket: %s", exc)
                    socket.close(linger=SOCKET_LINGER_MS)
                    socket = self._open_req_socket()
                    continue
                if self._handle_control_reply(reply):
                    break
        finally:
            socket.close(linger=SOCKET_LINGER_MS)

    def _handle_control_reply(self, reply: bytes) -> bool:
        """Act on an orchestrator reply. Returns ``True`` if capture should stop."""
        try:
            command, _stage, _payload = decode_control_message(reply)
        except ValueError as exc:
            logger.debug("ignoring malformed control reply: %s", exc)
            return False
        if command == ControlCommand.STOP:
            logger.info("orchestrator requested STOP")
            self.stop()
            return True
        return False


# --------------------------------------------------------------------------------------------- #
# Entry point                                                                                   #
# --------------------------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the capture process."""
    parser = argparse.ArgumentParser(description="GStreamer webcam capture for HOT3D hand pose.")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="V4L2 device path")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="capture width (px)")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="capture height (px)")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="capture frame rate")
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=DEFAULT_JPEG_QUALITY,
        help="JPEG encoder quality 0..100",
    )
    parser.add_argument(
        "--test-source",
        action="store_true",
        help="use videotestsrc instead of a real camera (runs without a webcam, e.g. in WSL)",
    )
    parser.add_argument(
        "--no-control",
        action="store_true",
        help="disable the orchestrator heartbeat client",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the capture process from the command line."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    capture = FrameCapture(
        device=args.device,
        width=args.width,
        height=args.height,
        fps=args.fps,
        jpeg_quality=args.jpeg_quality,
        use_test_source=args.test_source,
        enable_control=not args.no_control,
    )

    def _handle_signal(signum: int, _frame: FrameType | None) -> None:
        logger.info("received signal %s; shutting down", signum)
        capture.stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    capture.start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
