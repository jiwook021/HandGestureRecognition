"""MediaPipe hand localizer stage for the HOT3D hand-pose pipeline.

This is the middle of the data plane. It SUBscribes to the capture process on
:data:`~src.contracts.CAPTURE_PUB_ENDPOINT` (the localizer CONNECTS — see the socket-topology
docstring in ``src/contracts.py``), decodes each JPEG frame, runs the **MediaPipe Tasks
HandLandmarker** (the legacy ``mp.solutions.hands`` solution is absent in mediapipe 0.10.33),
selects hands by handedness (``"right"``, ``"left"``, or ``"both"``), computes each one's bounding
box from the hand landmarks, turns that into a
padded square crop box via :func:`~src.contracts.square_and_pad`, crops and resizes to
``CROP_SIZE x CROP_SIZE``, and publishes **one crop message per detected hand** on
:data:`~src.contracts.CROP_PUB_ENDPOINT` (which this process BINDS). The ONNX pose worker
SUBscribes to that endpoint.

Handedness convention: the published label is MediaPipe's raw ``category_name`` (``"Right"`` /
``"Left"``). MediaPipe classifies handedness assuming a **selfie-mirrored** image; this stage
forwards that label verbatim and never flips it — the downstream pose worker mirrors ``"Left"``
crops at inference time (see the mirror-at-inference design).

MediaPipe is the **cropper only** — it never produces the final pose; the trained model does. The
crop convention here (``square_and_pad`` + ``CROP_SIZE``) is identical to the one the
``handgesture-train`` dataset loader uses on GT-projected bboxes, so train and inference share a
single input distribution.

A separate heartbeat thread runs an optional, robust control-plane ``REQ`` client to
:data:`~src.contracts.CONTROL_ENDPOINT` (Lazy Pirate); an absent orchestrator never wedges the
localizer.

Crop wire format (shared with the pose worker + tests via :func:`encode_crop_message` /
:func:`decode_crop_message`)::

    part 0: 8-byte big-endian IEEE-754 double  -> source capture timestamp (seconds)
    part 1: 8-byte big-endian IEEE-754 double  -> MediaPipe detection confidence
    part 2: 6 big-endian int32 ("!6i")         -> crop_box (left, top, right, bottom) +
                                                  frame width + frame height (source pixels)
    part 3: handedness label bytes (utf-8, e.g. b"Right")
    part 4: crop payload bytes (JPEG-encoded by default)

The crop_box + frame size let the web front-end place each hand at its real frame location and
let the pose worker compute frame-space interactions; both hands of a frame share the frame size.

``mediapipe`` is imported lazily inside :class:`HandLocalizer` so this module imports cleanly
without it; the pure helpers (:func:`landmarks_to_bbox`, the crop codec) carry no MediaPipe
dependency and are unit-testable on synthetic numpy data.
"""

from __future__ import annotations

import argparse
import logging
import signal
import struct
import threading
from collections.abc import Sequence
from types import FrameType
from typing import TYPE_CHECKING

import cv2
import numpy as np
import zmq

from src.capture.gstreamer_capture import decode_frame_message
from src.contracts import (
    CAPTURE_PUB_ENDPOINT,
    CONTROL_ENDPOINT,
    CROP_PUB_ENDPOINT,
    CROP_SIZE,
    ControlCommand,
    decode_control_message,
    encode_control_message,
    square_and_pad,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    import numpy.typing as npt

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers)                                                            #
# --------------------------------------------------------------------------------------------- #
STAGE_NAME: str = "localize"
TIMESTAMP_STRUCT_FORMAT: str = "!d"  # big-endian IEEE-754 double
CONFIDENCE_STRUCT_FORMAT: str = "!d"  # big-endian IEEE-754 double
# crop_box (left, top, right, bottom) + frame_width + frame_height, all big-endian int32.
GEOMETRY_STRUCT_FORMAT: str = "!6i"
CROP_MESSAGE_PART_COUNT: int = 5
# OPTIONAL 6th part (emitted under --emit-pose-landmarks for the cpp-onnx + mediapipe hybrid path):
# this hand's MediaPipe pose forwarded as crop-relative 21*2 (x,y interleaved) big-endian float32.
POSE_LANDMARK_STRUCT_FORMAT: str = "!42f"  # 21 keypoints * 2 coords
CROP_MESSAGE_PART_COUNT_WITH_POSE: int = 6

# MediaPipe raw handedness labels (``category_name``). MediaPipe classifies handedness assuming a
# selfie-mirrored image; we forward whichever label it emits as-is and never auto-flip the input.
RIGHT_HAND_LABEL: str = "Right"
LEFT_HAND_LABEL: str = "Left"

# Hand-selection filter values accepted by :func:`locate_hands` / ``--hands`` / ``HandLocalizer``.
HANDS_RIGHT: str = "right"
HANDS_LEFT: str = "left"
HANDS_BOTH: str = "both"
HANDS_CHOICES: tuple[str, ...] = (HANDS_RIGHT, HANDS_LEFT, HANDS_BOTH)
DEFAULT_HANDS: str = HANDS_BOTH

# Maps a lowercase filter value to the MediaPipe ``category_name`` it admits (``None`` = any hand).
_HANDS_FILTER_LABEL: dict[str, str | None] = {
    HANDS_RIGHT: RIGHT_HAND_LABEL,
    HANDS_LEFT: LEFT_HAND_LABEL,
    HANDS_BOTH: None,
}

# MediaPipe HandLandmarker (Tasks API) configuration.
MAX_NUM_HANDS: int = 2  # detect both so we can pick the right one by handedness
MIN_DETECTION_CONFIDENCE: float = 0.5
MIN_TRACKING_CONFIDENCE: float = 0.5
MIN_HAND_PRESENCE_CONFIDENCE: float = 0.5
# Default path to the downloaded HandLandmarker model asset (float16 bundle).
DEFAULT_LANDMARKER_MODEL_PATH: str = "models/hand_landmarker.task"

# Crop encoding.
JPEG_EXTENSION: str = ".jpg"
DEFAULT_JPEG_QUALITY: int = 90
JPEG_QUALITY_MIN: int = 0
JPEG_QUALITY_MAX: int = 100

# Socket / lifecycle tuning (mirrors the capture process).
SOCKET_LINGER_MS: int = 0  # close promptly on stop()
HEARTBEAT_PERIOD_S: float = 2.0
HEARTBEAT_RECV_TIMEOUT_MS: int = 1000
RECV_POLL_TIMEOUT_MS: int = 200  # bound the SUB recv so stop() is prompt
MIN_CROP_SIDE_PX: int = 1  # a degenerate (border-clamped) crop with no area is skipped


# --------------------------------------------------------------------------------------------- #
# Pure geometry helper (no mediapipe / cv2 dependency — imported by the tests)                  #
# --------------------------------------------------------------------------------------------- #
def landmarks_to_bbox(
    landmarks: Sequence[tuple[float, float]] | npt.NDArray[np.floating],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Compute a pixel-space bounding box from normalized hand landmarks.

    MediaPipe emits landmark coordinates normalized to ``[0, 1]`` relative to the image. This
    helper stays free of MediaPipe types so it is unit-testable: pass a plain ``(N, 2)`` array (or
    sequence of ``(x, y)`` pairs) of normalized coordinates; the localizer extracts those from the
    MediaPipe landmark list. The returned box is ready to hand straight to
    :func:`~src.contracts.square_and_pad`.

    Args:
        landmarks: normalized ``(x, y)`` coordinates in ``[0, 1]`` (a sequence of pairs or an
            ``(N, 2)`` numpy array). Must be non-empty.
        image_width: source image width in pixels (positive).
        image_height: source image height in pixels (positive).

    Returns:
        ``(x_min, y_min, x_max, y_max)`` in pixel coordinates, clamped to the image bounds.

    Raises:
        ValueError: if ``landmarks`` is empty, not 2-D ``(N, 2)``, or the image dims are not
            positive.
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"image dims must be positive, got {image_width}x{image_height}")

    coords = np.asarray(landmarks, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] == 0 or coords.shape[1] != 2:
        raise ValueError(f"landmarks must be a non-empty (N, 2) array, got shape {coords.shape}")

    xs_px = coords[:, 0] * float(image_width)
    ys_px = coords[:, 1] * float(image_height)
    return (
        float(np.min(xs_px)),
        float(np.min(ys_px)),
        float(np.max(xs_px)),
        float(np.max(ys_px)),
    )


# --------------------------------------------------------------------------------------------- #
# Pure crop wire-format helpers (no mediapipe / cv2 dependency — shared with the pose worker)   #
# --------------------------------------------------------------------------------------------- #
def encode_crop_message(
    crop_bytes: bytes,
    handedness: str,
    confidence: float,
    timestamp: float,
    crop_box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    pose_landmarks: list[float] | None = None,
) -> list[bytes]:
    """Encode a hand crop plus its metadata into a multipart ZMQ message.

    The crop payload is treated as opaque bytes (JPEG by default, but the codec is
    format-agnostic), so tests can round-trip arbitrary bytes without an image library.

    Args:
        crop_bytes: the encoded crop payload (JPEG bytes from the localizer).
        handedness: MediaPipe handedness label of the selected hand (e.g. ``"Right"``).
        confidence: MediaPipe detection confidence in ``[0, 1]``.
        timestamp: source capture timestamp in seconds (propagated from the frame message).
        crop_box: this hand's source-frame position ``(left, top, right, bottom)`` in pixels.
        frame_width: source frame width in pixels (shared by both hands of the frame).
        frame_height: source frame height in pixels (shared by both hands of the frame).

    Returns:
        A :data:`CROP_MESSAGE_PART_COUNT`-part message ready for ``send_multipart``.
    """
    timestamp_bytes = struct.pack(TIMESTAMP_STRUCT_FORMAT, timestamp)
    confidence_bytes = struct.pack(CONFIDENCE_STRUCT_FORMAT, confidence)
    left, top, right, bottom = crop_box
    geometry_bytes = struct.pack(
        GEOMETRY_STRUCT_FORMAT, left, top, right, bottom, frame_width, frame_height
    )
    handedness_bytes = handedness.encode("utf-8")
    parts = [timestamp_bytes, confidence_bytes, geometry_bytes, handedness_bytes, crop_bytes]
    if pose_landmarks is not None:
        # OPTIONAL 6th part: crop-relative 21*2 (x,y) MediaPipe landmarks as big-endian float32.
        parts.append(struct.pack(POSE_LANDMARK_STRUCT_FORMAT, *pose_landmarks))
    return parts


def decode_crop_message(
    parts: list[bytes],
) -> tuple[bytes, str, float, float, tuple[int, int, int, int], int, int]:
    """Decode a multipart crop message produced by :func:`encode_crop_message`.

    Args:
        parts: the multipart message ``[timestamp, confidence, geometry, handedness, crop]``.

    Returns:
        ``(crop_bytes, handedness, confidence, timestamp, crop_box, frame_width, frame_height)``
        where ``crop_box`` is a ``(left, top, right, bottom)`` int tuple in source-frame pixels.

    Raises:
        ValueError: if the message does not have exactly :data:`CROP_MESSAGE_PART_COUNT` parts or
            the packed numeric fields are malformed.
    """
    if len(parts) not in (CROP_MESSAGE_PART_COUNT, CROP_MESSAGE_PART_COUNT_WITH_POSE):
        raise ValueError(
            f"crop message must have {CROP_MESSAGE_PART_COUNT} parts, got {len(parts)}"
        )
    # The OPTIONAL 6th part (pose landmarks) is consumed only by the C++ worker; Python ignores it
    # and keeps the stable 7-tuple return that the Python worker + tests rely on.
    timestamp_bytes, confidence_bytes, geometry_bytes, handedness_bytes, crop_bytes = parts[
        :CROP_MESSAGE_PART_COUNT
    ]
    try:
        (timestamp,) = struct.unpack(TIMESTAMP_STRUCT_FORMAT, timestamp_bytes)
        (confidence,) = struct.unpack(CONFIDENCE_STRUCT_FORMAT, confidence_bytes)
        left, top, right, bottom, frame_width, frame_height = struct.unpack(
            GEOMETRY_STRUCT_FORMAT, geometry_bytes
        )
    except struct.error as exc:
        raise ValueError(f"malformed crop numeric field: {exc}") from exc
    handedness = handedness_bytes.decode("utf-8")
    crop_box = (int(left), int(top), int(right), int(bottom))
    return (
        crop_bytes,
        handedness,
        float(confidence),
        float(timestamp),
        crop_box,
        int(frame_width),
        int(frame_height),
    )


# --------------------------------------------------------------------------------------------- #
# Reusable, socket-free hand-crop helpers (shared by the localizer loop and the offline demos)  #
# --------------------------------------------------------------------------------------------- #
def _make_landmarker_options(model_path: str) -> object:
    """Build the shared IMAGE-mode ``HandLandmarkerOptions`` (single config source).

    Lazily imports MediaPipe so this module imports cleanly without it. The configuration here is
    the single definition reused by both the live :class:`HandLocalizer` and the offline demos.
    """
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarkerOptions, RunningMode

    return HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.IMAGE,
        num_hands=MAX_NUM_HANDS,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )


def build_image_landmarker(model_path: str = DEFAULT_LANDMARKER_MODEL_PATH) -> object:
    """Construct a one-shot IMAGE-mode MediaPipe Tasks ``HandLandmarker``.

    Mirrors :meth:`HandLocalizer._build_mediapipe_hands` but is a free function so offline tools
    (image / video demos) can build a detector without standing up the ZMQ localizer process.

    Args:
        model_path: path to the downloaded HandLandmarker ``.task`` model asset.

    Returns:
        A ``mediapipe.tasks.python.vision.HandLandmarker`` ready for ``detect``.
    """
    from mediapipe.tasks.python.vision import HandLandmarker

    return HandLandmarker.create_from_options(_make_landmarker_options(model_path))


# (crop_bgr, handedness, confidence, crop_box, pose_landmarks_crop_relative). The 5th element is
# this hand's MediaPipe landmarks converted to CROP-RELATIVE [0,1] flat (x0,y0,...,x20,y20), so the
# C++ worker can use them as the pose directly. It is always computed; whether it is actually put
# on the wire is gated by the localizer's --emit-pose-landmarks flag.
CropResult = tuple["npt.NDArray[np.uint8]", str, float, tuple[int, int, int, int], list[float]]


def _landmarks_to_crop_relative(
    normalized: list[tuple[float, float]],
    crop_box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> list[float]:
    """Map full-frame normalized [0,1] landmarks to CROP-RELATIVE [0,1], flattened (x,y).

    The crop box was derived from these same landmarks via ``square_and_pad``, so the mapping is
    the exact inverse of the crop: ``cx = (fx*W - left)/(right-left)``,
    ``cy = (fy*H - top)/(bottom-top)``.
    """
    left, top, right, bottom = crop_box
    crop_width = max(right - left, 1)
    crop_height = max(bottom - top, 1)
    flat: list[float] = []
    for full_x, full_y in normalized:
        flat.append((full_x * image_width - left) / crop_width)
        flat.append((full_y * image_height - top) / crop_height)
    return flat


def locate_hands(
    frame_bgr: npt.NDArray[np.uint8],
    landmarker: object,
    *,
    hands: str = DEFAULT_HANDS,
    crop_size: int = CROP_SIZE,
) -> list[CropResult]:
    """Detect every hand matching ``hands`` and return each one's square, resized crop.

    Runs the MediaPipe ``HandLandmarker`` once, then for each detected hand whose handedness passes
    the ``hands`` filter computes its bbox via :func:`landmarks_to_bbox`, squares + pads it with
    :func:`~src.contracts.square_and_pad`, and crops + resizes to ``crop_size x crop_size``. A hand
    whose padded crop box is degenerate is skipped (it never aborts the other hands).

    Args:
        frame_bgr: source ``[H, W, 3]`` uint8 BGR frame.
        landmarker: a ``HandLandmarker`` from :func:`build_image_landmarker` (or the localizer).
        hands: handedness filter — ``"right"`` / ``"left"`` keep only that MediaPipe label,
            ``"both"`` keeps every detected hand. Case-insensitive.
        crop_size: square crop side length in pixels (must match the training ``CROP_SIZE``).

    Returns:
        A list of ``(crop_bgr, handedness, confidence, crop_box)`` tuples (possibly empty), in
        MediaPipe's detection order. ``handedness`` is the **raw** MediaPipe label (``"Right"`` /
        ``"Left"``) forwarded as-is — the worker mirrors ``"Left"`` crops at inference time.

    Raises:
        ValueError: if ``hands`` is not one of :data:`HANDS_CHOICES`.
    """
    wanted_label = _resolve_hands_filter(hands)

    import mediapipe as mp

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # MediaPipe expects RGB
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    detection = landmarker.detect(mp_image)  # type: ignore[attr-defined]
    return _select_crops_from_detection(detection, frame_bgr, wanted_label, crop_size)


def _resolve_hands_filter(hands: str) -> str | None:
    """Validate the ``hands`` selector and return the admitted label (``None`` means any)."""
    key = hands.lower()
    if key not in _HANDS_FILTER_LABEL:
        raise ValueError(f"hands must be one of {HANDS_CHOICES}, got {hands!r}")
    return _HANDS_FILTER_LABEL[key]


def _select_crops_from_detection(
    detection: object,
    frame_bgr: npt.NDArray[np.uint8],
    wanted_label: str | None,
    crop_size: int,
) -> list[CropResult]:
    """Turn a MediaPipe ``HandLandmarkerResult`` into filtered crop tuples (no mediapipe import).

    Kept free of MediaPipe so the selection + crop logic is unit-testable with a fake detection
    stub. ``wanted_label`` is the MediaPipe ``category_name`` to keep, or ``None`` to keep all.
    """
    hand_landmarks = getattr(detection, "hand_landmarks", None)
    handedness = getattr(detection, "handedness", None)
    if not hand_landmarks or not handedness:
        return []

    image_height, image_width = frame_bgr.shape[:2]
    crops: list[CropResult] = []
    for landmarks, hand_categories in zip(hand_landmarks, handedness, strict=True):
        category = hand_categories[0]  # top-1 handedness classification for this hand
        label = str(category.category_name)
        if wanted_label is not None and label != wanted_label:
            continue
        normalized = [(lm.x, lm.y) for lm in landmarks]
        bbox = landmarks_to_bbox(normalized, image_width, image_height)
        crop_box = square_and_pad(bbox, image_width, image_height)
        crop = _crop_and_resize(frame_bgr, crop_box, crop_size)
        if crop is None:
            continue  # degenerate crop for this hand — skip it, keep scanning the rest
        pose_landmarks = _landmarks_to_crop_relative(
            normalized, crop_box, image_width, image_height
        )
        crops.append((crop, label, float(category.score), crop_box, pose_landmarks))
    return crops


def locate_and_crop(
    frame_bgr: npt.NDArray[np.uint8],
    landmarker: object,
    *,
    prefer_right: bool = True,
    crop_size: int = CROP_SIZE,
) -> tuple[npt.NDArray[np.uint8], str, float] | None:
    """Detect a hand in ``frame_bgr`` and return its square, resized crop. Pure (no ZMQ/JPEG).

    Thin wrapper over :func:`locate_hand` that drops the crop box. Kept for backward compatibility.

    Args:
        frame_bgr: source ``[H, W, 3]`` uint8 BGR frame.
        landmarker: a ``HandLandmarker`` from :func:`build_image_landmarker` (or the localizer).
        prefer_right: when ``True`` (live default), only a hand labelled ``"Right"`` is returned;
            when ``False`` (demo default), fall back to the first detected hand.
        crop_size: square crop side length in pixels (must match the training ``CROP_SIZE``).

    Returns:
        ``(crop_bgr, handedness, confidence)`` where ``crop_bgr`` is ``[crop_size, crop_size, 3]``
        uint8 BGR, ``handedness`` is the MediaPipe label, and ``confidence`` is its score; or
        ``None`` when no qualifying hand is found or the crop box is degenerate.
    """
    located = locate_hand(
        frame_bgr, landmarker, prefer_right=prefer_right, crop_size=crop_size
    )
    if located is None:
        return None
    crop_bgr, handedness, confidence, _crop_box, _landmarks = located
    return crop_bgr, handedness, confidence


def locate_hand(
    frame_bgr: npt.NDArray[np.uint8],
    landmarker: object,
    *,
    prefer_right: bool = True,
    crop_size: int = CROP_SIZE,
) -> CropResult | None:
    """Like :func:`locate_and_crop` but also return the source-frame crop box.

    Backward-compatible single-hand convenience over :func:`locate_hands`: when ``prefer_right`` it
    filters to ``"right"``, otherwise it takes the first of every detected hand (``"both"``). The
    extra ``crop_box`` (``(left, top, right, bottom)`` in source-frame pixels) lets callers map
    crop-relative keypoints back onto the full frame (used by the offline video demo).

    Returns:
        ``(crop_bgr, handedness, confidence, crop_box)`` or ``None`` when no qualifying hand is
        found or its crop box is degenerate.
    """
    selector = HANDS_RIGHT if prefer_right else HANDS_BOTH
    located = locate_hands(frame_bgr, landmarker, hands=selector, crop_size=crop_size)
    return located[0] if located else None


def _crop_and_resize(
    frame_bgr: npt.NDArray[np.uint8], crop_box: tuple[int, int, int, int], crop_size: int
) -> npt.NDArray[np.uint8] | None:
    """Crop ``frame_bgr`` to ``crop_box``, resize to a ``crop_size`` square (``None`` if empty)."""
    left, top, right, bottom = crop_box
    if right - left < MIN_CROP_SIDE_PX or bottom - top < MIN_CROP_SIDE_PX:
        logger.debug("degenerate crop box %s; skipping", crop_box)
        return None
    crop = frame_bgr[top:bottom, left:right]
    resized = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(resized, dtype=np.uint8)


# --------------------------------------------------------------------------------------------- #
# Localizer process                                                                             #
# --------------------------------------------------------------------------------------------- #
class HandLocalizer:
    """Subscribe to capture frames, crop the selected hand(s) with MediaPipe, publish crops.

    Sockets are single-thread-owned: the main thread owns the SUB and PUB sockets (it is the only
    thread that polls / publishes) and the heartbeat thread owns the REQ socket. Only the shared
    :class:`zmq.Context` crosses threads, which is safe.
    """

    def __init__(
        self,
        *,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        crop_size: int = CROP_SIZE,
        flip_input: bool = False,
        hands: str = DEFAULT_HANDS,
        landmarker_model_path: str = DEFAULT_LANDMARKER_MODEL_PATH,
        capture_endpoint: str = CAPTURE_PUB_ENDPOINT,
        crop_endpoint: str = CROP_PUB_ENDPOINT,
        control_endpoint: str = CONTROL_ENDPOINT,
        enable_control: bool = True,
        emit_pose_landmarks: bool = False,
    ) -> None:
        if not JPEG_QUALITY_MIN <= jpeg_quality <= JPEG_QUALITY_MAX:
            raise ValueError(
                f"jpeg_quality must be in [{JPEG_QUALITY_MIN}, {JPEG_QUALITY_MAX}], "
                f"got {jpeg_quality}"
            )
        if crop_size <= 0:
            raise ValueError(f"crop_size must be positive, got {crop_size}")
        if hands.lower() not in HANDS_CHOICES:
            raise ValueError(f"hands must be one of {HANDS_CHOICES}, got {hands!r}")

        self._jpeg_quality = jpeg_quality
        self._crop_size = crop_size
        self._flip_input = flip_input
        self._emit_pose_landmarks = emit_pose_landmarks
        self._hand_filter = hands.lower()
        self._landmarker_model_path = landmarker_model_path
        self._capture_endpoint = capture_endpoint
        self._crop_endpoint = crop_endpoint
        self._control_endpoint = control_endpoint
        self._enable_control = enable_control

        self._context = zmq.Context.instance()
        self._sub_socket: zmq.Socket | None = None
        self._pub_socket: zmq.Socket | None = None
        # mediapipe.tasks.vision.HandLandmarker, typed loosely (lazy import).
        self._hands: object | None = None

        self._stop_lock = threading.Lock()
        self._stopping = False
        self._running = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_stop = threading.Event()

    # ----------------------------------------------------------------------------------------- #
    # Lifecycle                                                                                  #
    # ----------------------------------------------------------------------------------------- #
    def start(self) -> None:
        """Open sockets, build MediaPipe Hands, and run the receive/crop/publish loop (blocking).

        Blocks until :meth:`stop` is called (from a signal handler or the heartbeat thread).
        """
        self._hands = self._build_mediapipe_hands()

        self._sub_socket = self._context.socket(zmq.SUB)
        self._sub_socket.setsockopt(zmq.LINGER, SOCKET_LINGER_MS)
        self._sub_socket.setsockopt(zmq.SUBSCRIBE, b"")  # subscribe to all frames
        self._sub_socket.connect(self._capture_endpoint)
        logger.info("localizer SUB connected to %s", self._capture_endpoint)

        self._pub_socket = self._context.socket(zmq.PUB)
        self._pub_socket.setsockopt(zmq.LINGER, SOCKET_LINGER_MS)
        self._pub_socket.bind(self._crop_endpoint)
        logger.info("localizer PUB bound on %s", self._crop_endpoint)

        if self._enable_control:
            self._start_heartbeat()

        self._running.set()
        logger.info("localizer running; press Ctrl-C to stop")
        try:
            self._receive_loop()
        finally:
            self.stop()

    def _build_mediapipe_hands(self) -> object:
        """Lazily import MediaPipe and construct a configured Tasks ``HandLandmarker``.

        Uses the new Tasks API (``mediapipe.tasks.vision.HandLandmarker``) in IMAGE running mode
        with the downloaded ``.task`` model asset; the legacy ``mp.solutions.hands`` solution is not
        shipped in mediapipe 0.10.33.
        """
        # Lazy import — the module imports cleanly without mediapipe so the pure helpers and tests
        # do not require it. Reuses the shared free-function builder so live and offline paths share
        # one detector configuration.
        return build_image_landmarker(self._landmarker_model_path)

    def _receive_loop(self) -> None:
        """Poll the SUB socket and process frames until stopped."""
        sub_socket = self._sub_socket
        if sub_socket is None:
            raise RuntimeError("receive loop started without a SUB socket")
        poller = zmq.Poller()
        poller.register(sub_socket, zmq.POLLIN)

        while self._running.is_set():
            events = dict(poller.poll(RECV_POLL_TIMEOUT_MS))
            if sub_socket not in events:
                continue
            try:
                parts = sub_socket.recv_multipart(flags=zmq.DONTWAIT)
            except zmq.Again:
                continue
            except zmq.ZMQError as exc:  # socket closed during shutdown — benign
                logger.debug("SUB recv failed (likely shutting down): %s", exc)
                break
            self._process_frame_message(parts)

    def _process_frame_message(self, parts: list[bytes]) -> None:
        """Decode one frame message, crop the selected hand(s), and publish one crop each."""
        try:
            jpeg_bytes, timestamp = decode_frame_message(parts)
        except ValueError as exc:
            logger.debug("dropping malformed frame message: %s", exc)
            return

        frame_bgr = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            logger.debug("cv2.imdecode returned None; dropping frame")
            return
        if self._flip_input:
            frame_bgr = cv2.flip(frame_bgr, 1)

        landmarker = self._hands
        if landmarker is None:
            return
        # ``frame_bgr.shape`` is ``(height, width, channels)``; both hands share this frame size.
        frame_height, frame_width = frame_bgr.shape[:2]
        # Reuse the shared, socket-free helper: filtered detection + square_and_pad + resize. One
        # crop message is published per detected hand using that hand's REAL MediaPipe handedness;
        # each carries its source-frame crop_box + the frame size so the front-end / worker can map
        # the hand back to its real frame location.
        for crop_bgr, handedness, confidence, crop_box, pose_landmarks in locate_hands(
            frame_bgr, landmarker, hands=self._hand_filter, crop_size=self._crop_size
        ):
            crop_bytes = self._encode_crop(crop_bgr)
            if crop_bytes is None:
                continue
            self._publish_crop(
                crop_bytes,
                handedness,
                confidence,
                timestamp,
                crop_box,
                int(frame_width),
                int(frame_height),
                pose_landmarks,
            )

    def _encode_crop(self, crop_bgr: npt.NDArray[np.uint8]) -> bytes | None:
        """JPEG-encode an already-resized ``crop_size`` square crop. ``None`` on encode failure."""
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
        success, buffer = cv2.imencode(JPEG_EXTENSION, crop_bgr, encode_params)
        if not success:
            logger.warning("cv2.imencode failed for crop; dropping frame")
            return None
        return buffer.tobytes()

    def _publish_crop(
        self,
        crop_bytes: bytes,
        handedness: str,
        confidence: float,
        timestamp: float,
        crop_box: tuple[int, int, int, int],
        frame_width: int,
        frame_height: int,
        pose_landmarks: list[float] | None = None,
    ) -> None:
        """Publish one encoded crop with its metadata (handedness + frame geometry) on PUB.

        The crop_box (source-frame position) and frame size travel with each crop so the web
        front-end can place hands at their real locations and the worker can compute
        frame-space interactions. ``pose_landmarks`` (crop-relative MediaPipe pose) is forwarded as
        the optional 6th part ONLY when this localizer was started with ``--emit-pose-landmarks``.
        """
        socket = self._pub_socket
        if socket is None:
            return
        message = encode_crop_message(
            crop_bytes,
            handedness,
            confidence,
            timestamp,
            crop_box,
            frame_width,
            frame_height,
            pose_landmarks if self._emit_pose_landmarks else None,
        )
        try:
            socket.send_multipart(message, flags=zmq.DONTWAIT)
        except zmq.Again:
            logger.debug("PUB high-water mark reached; dropping crop")
        except zmq.ZMQError as exc:  # socket closed during shutdown — benign
            logger.debug("PUB send failed (likely shutting down): %s", exc)

    def stop(self) -> None:
        """Stop the loop, end the heartbeat, close sockets, and release MediaPipe. Idempotent."""
        with self._stop_lock:
            if self._stopping:
                return
            self._stopping = True

        logger.info("stopping localizer")
        self._running.clear()
        self._heartbeat_stop.set()

        if (
            self._heartbeat_thread is not None
            and self._heartbeat_thread.is_alive()
            and threading.current_thread() is not self._heartbeat_thread
        ):
            self._heartbeat_thread.join(timeout=HEARTBEAT_PERIOD_S + 1.0)

        if self._sub_socket is not None:
            self._sub_socket.close(linger=SOCKET_LINGER_MS)
            self._sub_socket = None
        if self._pub_socket is not None:
            self._pub_socket.close(linger=SOCKET_LINGER_MS)
            self._pub_socket = None

        hands = self._hands
        if hands is not None:
            close = getattr(hands, "close", None)
            if callable(close):
                close()
            self._hands = None
        logger.info("localizer stopped")

    # ----------------------------------------------------------------------------------------- #
    # Control / heartbeat (optional, robust Lazy-Pirate REQ client)                             #
    # ----------------------------------------------------------------------------------------- #
    def _start_heartbeat(self) -> None:
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, name="localize-heartbeat", daemon=True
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
        """Act on an orchestrator reply. Returns ``True`` if the localizer should stop."""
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
    """Parse command-line arguments for the localizer process."""
    parser = argparse.ArgumentParser(
        description="MediaPipe hand localizer for HOT3D hand pose."
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=DEFAULT_JPEG_QUALITY,
        help="JPEG encoder quality 0..100 for the published crop",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=CROP_SIZE,
        help="square crop side length (must match training CROP_SIZE)",
    )
    parser.add_argument(
        "--flip-input",
        action="store_true",
        help="horizontally flip the frame before MediaPipe (selfie-view); off by default",
    )
    parser.add_argument(
        "--hands",
        choices=HANDS_CHOICES,
        default=DEFAULT_HANDS,
        help="which hand(s) to localize and publish: right, left, or both (default: both)",
    )
    parser.add_argument(
        "--landmarker-model",
        type=str,
        default=DEFAULT_LANDMARKER_MODEL_PATH,
        help="path to the MediaPipe HandLandmarker .task model asset",
    )
    parser.add_argument(
        "--no-control",
        action="store_true",
        help="disable the orchestrator heartbeat client",
    )
    parser.add_argument(
        "--emit-pose-landmarks",
        action="store_true",
        help=(
            "forward each hand's MediaPipe pose landmarks as an optional 6th crop-message part "
            "(crop-relative 21x2 float32); used by the C++ worker's --pose-provider mediapipe path"
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the localizer process from the command line."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    localizer = HandLocalizer(
        jpeg_quality=args.jpeg_quality,
        crop_size=args.crop_size,
        flip_input=args.flip_input,
        hands=args.hands,
        landmarker_model_path=args.landmarker_model,
        enable_control=not args.no_control,
        emit_pose_landmarks=args.emit_pose_landmarks,
    )

    def _handle_signal(signum: int, _frame: FrameType | None) -> None:
        logger.info("received signal %s; shutting down", signum)
        localizer.stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    localizer.start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
