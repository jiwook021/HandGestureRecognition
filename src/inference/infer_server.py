"""ONNX-Runtime hand-pose worker that hosts the browser WebSocket.

This is the tail of the data plane. It SUBscribes (ZeroMQ ``SUB``) to the right-hand crops the
MediaPipe localizer publishes on :data:`~src.contracts.CROP_PUB_ENDPOINT` (CONNECT — the localizer
BINDS that endpoint), runs the trained model through ONNX Runtime, flattens the per-frame keypoints
to a list of length ``NUM_KEYPOINTS * coord_dim``, and broadcasts the resulting
``{keypoints, handedness, confidence, ts}`` JSON payload to every connected WebSocket client. The
WebSocket server is BOUND on :data:`~src.contracts.WEBSOCKET_HOST` /
:data:`~src.contracts.WEBSOCKET_PORT` (see the socket-topology docstring in ``src/contracts.py``).

Two model families are supported, auto-detected from the session input rank (or forced by
``--temporal``):

* **CNN** (single-frame, input rank 4 ``[B, C, S, S]``): one crop in, one keypoint set out.
* **Temporal** (GRU / Transformer, input rank 5 ``[B, T, C, S, S]``): a sliding window of the last
  ``seq_len`` crops is fed as a full clip ``[1, seq_len, C, S, S]`` and ONLY the last timestep's
  keypoints are emitted. Before the window fills, the clip is left-padded by repeating the first
  crop seen.

Both hands are supported from the single right-hand pose model: a left hand's crop is horizontally
flipped before inference and its predicted keypoint x are un-mirrored afterwards, so Left and Right
share one model while keeping independent per-hand temporal state (pose clip window, dynamic
keypoint window, interaction detector). On top of the static per-frame gesture classifier, an
optional dynamic (temporal keypoint-sequence) gesture recognizer and an always-on (unless
``--no-interaction``) rule-based pinch/zoom/swipe interaction detector enrich the payload; every
such field is optional, so with no extra models and interaction disabled the four-key pose-only
payload is byte-identical to the original.

``onnxruntime`` and ``websockets`` are imported lazily so this module imports cleanly without a
model present or those packages installed; the pure helpers :func:`preprocess_crop`,
:func:`postprocess_keypoints` and :func:`keypoints_xy_from_flat` are importable and unit-testable on
synthetic NumPy alone.

``decode_crop_message`` is imported lazily from ``src.localize.hand_localizer`` (a sibling unit in
the inference fan-out) at the point of use, so this module imports even before the localizer file
exists. That helper takes the multipart ZMQ message parts and returns the 7-tuple
``(crop_bytes, handedness, confidence, timestamp, crop_box, frame_width, frame_height)``, where
``crop_box`` is the hand's ``(left, top, right, bottom)`` source-frame position in pixels. The
crop_box + frame size are carried through to the WebSocket payload (so the front-end can place each
hand at its real frame location) and let the rule-based interaction set — including the two-handed
zoom / rotate / pan — be computed in FRAME space rather than in the (hand-following) crop space.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import threading
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from src.contracts import (
    CONTROL_ENDPOINT,
    CROP_PUB_ENDPOINT,
    CROP_SIZE,
    DYNAMIC_GESTURE_CLASSES,
    GESTURE_CLASSES,
    INTERACTION_CLASSES,
    KEYPOINT_NAMES,
    NUM_KEYPOINTS,
    ONNX_INPUT_NAME_CNN,
    ONNX_INPUT_NAME_DYNAMIC,
    ONNX_INPUT_NAME_GESTURE,
    ONNX_INPUT_NAME_TEMPORAL,
    ONNX_INPUT_NAME_TWO_HAND,
    ONNX_OUTPUT_NAME,
    ONNX_OUTPUT_NAME_DYNAMIC,
    ONNX_OUTPUT_NAME_GESTURE,
    ONNX_OUTPUT_NAME_TWO_HAND,
    TWO_HAND_FEATURE_DIM,
    TWO_HAND_INTERACTION_CLASSES,
    WEBSOCKET_HOST,
    WEBSOCKET_PORT,
    ControlCommand,
    KeypointMessage,
    build_keypoint_message,
    decode_control_message,
    encode_control_message,
)
from src.inference.pose_providers import (
    LIVE_PROVIDER_NAMES,
    PROVIDER_CNN,
    build_pose_provider,
)
from src.interaction.pinch_detector import (
    SingleHandInteractionDetector,
    TwoHandInteractionController,
)
from src.interaction.smoothing import KeypointSmoother

if TYPE_CHECKING:  # pragma: no cover - typing only, never imported at runtime
    import onnxruntime as ort
    import websockets.asyncio.server as ws_server
    import zmq

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers)                                                            #
# --------------------------------------------------------------------------------------------- #
STAGE_NAME: str = "infer"
RGB_CHANNELS: int = 3  # the model is trained on 3-channel RGB crops (see hot3d_dataset.py)
PIXEL_MAX: float = 255.0  # 8-bit image normalization divisor (matches the training loader)

CNN_INPUT_RANK: int = 4  # [batch, channels, S, S]
TEMPORAL_INPUT_RANK: int = 5  # [batch, seq, channels, S, S]
HWC_RANK: int = 3  # height, width, channels (incoming decoded crop)

DEFAULT_SEQ_LEN: int = 16  # sliding-window clip length for temporal models
DEFAULT_COORD_DIM: int = 2  # keypoint coordinate dimension D (2D default; 3 enables 3D)
MIN_COORD_DIM: int = 2
MAX_COORD_DIM: int = 3

DEFAULT_HANDEDNESS: str = "Right"  # the localizer selects the right hand
LEFT_HANDEDNESS: str = "Left"  # mirrored hand: flip crop in, un-mirror keypoints out
DEFAULT_CONFIDENCE: float = 1.0

# The pose model is trained on right hands only; a left hand is run by horizontally flipping its
# crop, then un-mirroring the predicted x of every keypoint via ``x -> MIRROR_ORIGIN - x``.
MIRROR_ORIGIN: float = 1.0  # normalized [0, 1] image coordinate space

DEFAULT_DYNAMIC_SEQ_LEN: int = 16  # keypoint-clip length fed to the dynamic-gesture model
DYNAMIC_KEYPOINT_DIM: int = 2  # the dynamic model consumes (x, y) only -> [T, 2 * NUM_KEYPOINTS]
DYNAMIC_CLIP_RANK: int = 3  # [batch, seq, 2 * NUM_KEYPOINTS]

DEFAULT_TWO_HAND_SEQ_LEN: int = 16  # keypoint-clip length fed to the learned two-hand model
TWO_HAND_PER_HAND_DIM: int = NUM_KEYPOINTS * 2  # one hand's 21*(x, y) == 42 of the 84-dim frame
TWO_HAND_NONE_CLASS: str = TWO_HAND_INTERACTION_CLASSES[0]  # index 0 == "none" -> emit None

# Frame-space pinch-point geometry (Apple-Vision-Pro interaction set is measured in FRAME px).
THUMB_TIP_INDEX: int = KEYPOINT_NAMES.index("THUMB_TIP")  # pinch point = thumb/index midpoint
INDEX_TIP_INDEX: int = KEYPOINT_NAMES.index("INDEX_FINGER_TIP")
MIDPOINT_DIVISOR: float = 2.0  # thumb/index midpoint averaging divisor
INTERACTION_NONE: str = INTERACTION_CLASSES[0]  # the "none" verb (no two-hand interaction)

CUDA_PROVIDER: str = "CUDAExecutionProvider"
CPU_PROVIDER: str = "CPUExecutionProvider"

SOCKET_LINGER_MS: int = 0  # close promptly on stop()
ZMQ_POLL_TIMEOUT_MS: int = 100  # bound poll so the stop event is honored promptly
HEARTBEAT_PERIOD_S: float = 2.0
HEARTBEAT_RECV_TIMEOUT_MS: int = 1000


# --------------------------------------------------------------------------------------------- #
# Pure helpers (no onnxruntime / websockets dependency — unit-testable on synthetic NumPy)      #
# --------------------------------------------------------------------------------------------- #
def preprocess_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """Turn a raw ``CROP_SIZE x CROP_SIZE`` BGR crop into a model-ready CHW float tensor.

    Mirrors the training loader (``src/data/hot3d_dataset.py``): 3-channel **RGB**, channels-first
    (CHW), float32 normalized to ``[0, 1]``. The incoming crop is BGR (OpenCV convention), so the
    channel order is reversed here to match the RGB distribution the model trained on — skipping
    this flip is the classic "crop drift -> model sees an unfamiliar input" bug.

    Args:
        crop_bgr: ``[CROP_SIZE, CROP_SIZE, 3]`` uint8/float BGR image as decoded from the wire.

    Returns:
        A ``[3, CROP_SIZE, CROP_SIZE]`` float32 array in ``[0, 1]``, RGB, channels-first.

    Raises:
        ValueError: if the crop is not a 3-channel ``CROP_SIZE x CROP_SIZE`` image.
    """
    if crop_bgr.ndim != HWC_RANK or crop_bgr.shape[2] != RGB_CHANNELS:
        raise ValueError(
            f"crop must be [H, W, {RGB_CHANNELS}]; got shape {tuple(crop_bgr.shape)}"
        )
    if crop_bgr.shape[0] != CROP_SIZE or crop_bgr.shape[1] != CROP_SIZE:
        raise ValueError(
            f"crop must be {CROP_SIZE}x{CROP_SIZE}; got {crop_bgr.shape[0]}x{crop_bgr.shape[1]}"
        )
    crop_rgb = crop_bgr[:, :, ::-1]  # BGR -> RGB
    crop_float = crop_rgb.astype(np.float32) / PIXEL_MAX
    crop_chw = np.transpose(crop_float, (2, 0, 1))  # HWC -> CHW
    return np.ascontiguousarray(crop_chw, dtype=np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over a 1-D logit vector (subtract max before exp)."""
    flat = np.asarray(logits, dtype=np.float32).reshape(-1)
    shifted = flat - np.max(flat)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials)


def postprocess_keypoints(raw_output: np.ndarray, coord_dim: int) -> list[float]:
    """Flatten a single frame's model output to ``NUM_KEYPOINTS * coord_dim`` floats.

    Accepts any model output whose trailing axes are ``[..., NUM_KEYPOINTS, coord_dim]`` and whose
    leading axes index a single sample/timestep (e.g. ``[1, 21, D]`` for the CNN, or one already
    sliced timestep of a temporal clip). All leading size-1 axes are squeezed away; the row-major
    flatten yields keypoint 0's coords, then keypoint 1's, and so on.

    Args:
        raw_output: array reducible to ``[NUM_KEYPOINTS, coord_dim]`` after squeezing size-1 axes.
        coord_dim: keypoint coordinate dimension D (2 or 3).

    Returns:
        A flat ``list[float]`` of length ``NUM_KEYPOINTS * coord_dim``.

    Raises:
        ValueError: if ``coord_dim`` is out of range or the output cannot be reduced to
            ``[NUM_KEYPOINTS, coord_dim]``.
    """
    if not MIN_COORD_DIM <= coord_dim <= MAX_COORD_DIM:
        raise ValueError(
            f"coord_dim must be in [{MIN_COORD_DIM}, {MAX_COORD_DIM}]; got {coord_dim}"
        )
    keypoints = np.asarray(raw_output, dtype=np.float32)
    keypoints = np.squeeze(keypoints)
    expected_shape = (NUM_KEYPOINTS, coord_dim)
    if keypoints.shape != expected_shape:
        raise ValueError(
            f"keypoints must reduce to {expected_shape}; got {tuple(np.asarray(raw_output).shape)}"
        )
    flat = keypoints.reshape(-1)
    return [float(value) for value in flat]


def keypoints_xy_from_flat(keypoints: list[float], coord_dim: int) -> np.ndarray:
    """Reshape a flat keypoint list to a ``[NUM_KEYPOINTS, 2]`` ``(x, y)`` array.

    The flat list is row-major ``[k0_x, k0_y(, k0_z), k1_x, ...]`` of length
    ``NUM_KEYPOINTS * coord_dim``. Both the rule-based interaction detector and the dynamic-gesture
    clip window consume only the ``(x, y)`` pair, so any trailing ``z`` (when ``coord_dim == 3``) is
    dropped here. The returned array is independent of the input list.

    Args:
        keypoints: flat list of length ``NUM_KEYPOINTS * coord_dim``.
        coord_dim: keypoint coordinate dimension D (2 or 3).

    Returns:
        A ``[NUM_KEYPOINTS, 2]`` float64 array of ``(x, y)`` coordinates.

    Raises:
        ValueError: if ``coord_dim`` is out of range or the list length is inconsistent with it.
    """
    if not MIN_COORD_DIM <= coord_dim <= MAX_COORD_DIM:
        raise ValueError(
            f"coord_dim must be in [{MIN_COORD_DIM}, {MAX_COORD_DIM}]; got {coord_dim}"
        )
    expected_length = NUM_KEYPOINTS * coord_dim
    if len(keypoints) != expected_length:
        raise ValueError(
            f"keypoints must have length {expected_length}; got {len(keypoints)}"
        )
    grid = np.asarray(keypoints, dtype=np.float64).reshape(NUM_KEYPOINTS, coord_dim)
    return np.ascontiguousarray(grid[:, :DYNAMIC_KEYPOINT_DIM])


def _frame_space_pinch_point(
    keypoints_xy: np.ndarray, crop_box: tuple[int, int, int, int]
) -> tuple[float, float]:
    """Map this hand's crop-relative thumb/index midpoint to FULL-FRAME pixel ``(x, y)``.

    The crop *follows* the hand, so a crop-relative midpoint barely moves as the hand sweeps the
    image; the Apple-Vision-Pro interaction set is therefore measured in FRAME space. The
    thumb-tip / index-tip midpoint ``(mx, my)`` is taken in crop-relative ``[0, 1]`` coordinates,
    then mapped through the hand's ``crop_box`` ``(left, top, right, bottom)`` (frame px):
    ``fx = left + mx * (right - left)``, ``fy = top + my * (bottom - top)``.

    Args:
        keypoints_xy: this frame's ``[NUM_KEYPOINTS, 2]`` crop-relative ``(x, y)`` keypoints.
        crop_box: this hand's source-frame ``(left, top, right, bottom)`` position in pixels.

    Returns:
        The thumb/index midpoint in full-frame pixel ``(x, y)``.
    """
    left, top, right, bottom = crop_box
    midpoint = (keypoints_xy[THUMB_TIP_INDEX] + keypoints_xy[INDEX_TIP_INDEX]) / MIDPOINT_DIVISOR
    frame_x = float(left) + float(midpoint[0]) * float(right - left)
    frame_y = float(top) + float(midpoint[1]) * float(bottom - top)
    return frame_x, frame_y


def _frame_space_keypoints(
    keypoints_xy: np.ndarray, crop_box: tuple[int, int, int, int]
) -> np.ndarray:
    """Map ALL crop-relative ``(x, y)`` keypoints to FULL-FRAME pixel coordinates.

    Generalizes :func:`_frame_space_pinch_point` (which maps only the thumb/index midpoint) to
    every keypoint: the crop *follows* the hand, so each crop-relative ``[0, 1]`` keypoint is mapped
    through the hand's ``crop_box`` ``(left, top, right, bottom)`` (frame px) with the same affine
    map applied per joint: ``fx = left + x * (right - left)``, ``fy = top + y * (bottom - top)``.
    The learned two-hand model consumes these full-frame keypoints (normalized by the frame
    diagonal) so its features survive the hand sweeping across the image.

    Args:
        keypoints_xy: this frame's ``[NUM_KEYPOINTS, 2]`` crop-relative ``(x, y)`` keypoints.
        crop_box: this hand's source-frame ``(left, top, right, bottom)`` position in pixels.

    Returns:
        A ``[NUM_KEYPOINTS, 2]`` float64 array of this hand's keypoints in full-frame pixels.
    """
    left, top, right, bottom = crop_box
    grid = np.asarray(keypoints_xy, dtype=np.float64).reshape(NUM_KEYPOINTS, DYNAMIC_KEYPOINT_DIM)
    scale = np.array([float(right - left), float(bottom - top)], dtype=np.float64)
    offset = np.array([float(left), float(top)], dtype=np.float64)
    return np.ascontiguousarray(grid * scale + offset)


# --------------------------------------------------------------------------------------------- #
# Pose worker                                                                                    #
# --------------------------------------------------------------------------------------------- #
class PoseWorker:
    """Run the ONNX hand-pose model on incoming crops and broadcast keypoints over WebSocket.

    The worker owns three concerns, each on its own thread of control:

    * a background **inference thread** that polls the ZMQ ``SUB`` socket, runs the model, and hands
      finished payloads to the asyncio loop;
    * the **asyncio WebSocket server** that fans each payload out to every connected client;
    * an optional **heartbeat thread** (Lazy-Pirate REQ client) so the orchestrator can supervise
      and ``STOP`` this stage.

    onnxruntime / websockets / zmq are imported lazily inside the methods that need them, so simply
    constructing or importing this class never requires those packages or a model file.
    """

    def __init__(
        self,
        onnx_path: str,
        *,
        temporal: bool | None = None,
        seq_len: int = DEFAULT_SEQ_LEN,
        coord_dim: int = DEFAULT_COORD_DIM,
        ws_host: str = WEBSOCKET_HOST,
        ws_port: int = WEBSOCKET_PORT,
        crop_endpoint: str = CROP_PUB_ENDPOINT,
        control_endpoint: str = CONTROL_ENDPOINT,
        enable_control: bool = True,
        gesture_onnx_path: str | None = None,
        gesture_classes: tuple[str, ...] = GESTURE_CLASSES,
        dynamic_onnx_path: str | None = None,
        dynamic_seq_len: int = DEFAULT_DYNAMIC_SEQ_LEN,
        dynamic_classes: tuple[str, ...] = DYNAMIC_GESTURE_CLASSES,
        two_hand_onnx_path: str | None = None,
        two_hand_seq_len: int = DEFAULT_TWO_HAND_SEQ_LEN,
        enable_interaction: bool = True,
        pose_provider: str = PROVIDER_CNN,
        enable_smoothing: bool = True,
    ) -> None:
        if not MIN_COORD_DIM <= coord_dim <= MAX_COORD_DIM:
            raise ValueError(
                f"coord_dim must be in [{MIN_COORD_DIM}, {MAX_COORD_DIM}]; got {coord_dim}"
            )
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1; got {seq_len}")
        if dynamic_seq_len < 1:
            raise ValueError(f"dynamic_seq_len must be >= 1; got {dynamic_seq_len}")
        if two_hand_seq_len < 1:
            raise ValueError(f"two_hand_seq_len must be >= 1; got {two_hand_seq_len}")
        if pose_provider not in LIVE_PROVIDER_NAMES:
            raise ValueError(
                f"pose_provider must be one of {LIVE_PROVIDER_NAMES}; got {pose_provider!r}"
            )

        self._onnx_path = onnx_path
        self._coord_dim = coord_dim
        self._ws_host = ws_host
        self._ws_port = ws_port
        self._crop_endpoint = crop_endpoint
        self._control_endpoint = control_endpoint
        self._enable_control = enable_control

        # Lazily populated ONNX state.
        self._session: ort.InferenceSession | None = None
        self._gesture_onnx_path = gesture_onnx_path
        self._gesture_classes = gesture_classes
        self._gesture_session: ort.InferenceSession | None = None
        self._input_name: str = ONNX_INPUT_NAME_CNN
        self._temporal_override = temporal
        self._temporal: bool = bool(temporal)
        self._seq_len = seq_len

        # Optional dynamic (temporal keypoint-sequence) gesture recognizer.
        self._dynamic_onnx_path = dynamic_onnx_path
        self._dynamic_seq_len = dynamic_seq_len
        self._dynamic_classes = dynamic_classes
        self._dynamic_session: ort.InferenceSession | None = None

        # Optional LEARNED two-hand interaction model (opt-in; rule-based controller is the default
        # and stays in charge whenever this session is None). Input is a per-PAIR sliding window of
        # [TWO_HAND_FEATURE_DIM] frames -> [1, T, 84]; output logits over the two-hand classes.
        self._two_hand_onnx_path = two_hand_onnx_path
        self._two_hand_seq_len = two_hand_seq_len
        self._two_hand_session: ort.InferenceSession | None = None

        self._enable_interaction = enable_interaction

        # Selectable live pose source. "cnn" keeps the inline ONNX path above (self._session); any
        # other provider (mediapipe) is built lazily in load_model() and called via
        # predict_crop. Built lazily so importing this module never pulls the heavy provider stack.
        self._pose_provider_name = pose_provider
        self._pose_provider: object | None = None

        # Per-hand One-Euro keypoint smoothing (1€ filter), keyed by handedness, created lazily so
        # Left and Right keep independent smoother state. Disabled when enable_smoothing is False.
        self._enable_smoothing = enable_smoothing
        self._smoothers: dict[str, KeypointSmoother] = {}

        # Once probed, caches whether the single-hand detector's add_frame accepts the optional
        # keypoints_z depth kwarg (a sibling unit is adding it); None until first probed.
        self._detector_accepts_z: bool | None = None

        # Per-hand state, keyed by the REAL handedness ("Right"/"Left"), created lazily on first
        # sighting so Left and Right stay temporally independent. The pose clip window is only used
        # for temporal pose models; the dynamic window and interaction detector are per-hand always.
        self._clip_windows: dict[str, deque[np.ndarray]] = {}
        self._dynamic_windows: dict[str, deque[np.ndarray]] = {}
        self._interaction_detectors: dict[str, SingleHandInteractionDetector] = {}

        # Two-hand fusion: one controller per worker, plus a per-hand last-observation buffer keyed
        # by handedness. Each entry is ``(pinch_point_frame, is_pinching, timestamp,
        # keypoints_frame)`` where ``keypoints_frame`` is this hand's ``[NUM_KEYPOINTS, 2]``
        # full-frame pixel keypoints; when the OTHER hand has an observation with the SAME timestamp
        # we fuse both into either the rule-based controller (default) or the learned two-hand model
        # (when its session is set).
        self._two_hand_controller = TwoHandInteractionController()
        self._last_hand_obs: dict[
            str, tuple[tuple[float, float], bool, float, np.ndarray]
        ] = {}
        # Per-PAIR sliding window of [TWO_HAND_FEATURE_DIM] frames feeding the learned model; one
        # per worker because a two-hand interaction is one (left || right) sequence, not per-hand.
        self._two_hand_window: deque[np.ndarray] = deque(maxlen=two_hand_seq_len)

        # Runtime / lifecycle state.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: set[ws_server.ServerConnection] = set()
        self._stop_event = threading.Event()
        self._infer_thread: threading.Thread | None = None
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_stop = threading.Event()
        self._stop_lock = threading.Lock()
        self._stopping = False

    # ----------------------------------------------------------------------------------------- #
    # Model loading + execution                                                                 #
    # ----------------------------------------------------------------------------------------- #
    def load_model(self) -> None:
        """Create the ONNX Runtime session (CUDA EP with CPU fallback) and detect the model rank.

        Raises:
            FileNotFoundError: if the model path does not exist.
            RuntimeError: if the session reports an unexpected input rank.
        """
        import onnxruntime as ort  # lazy: module imports without onnxruntime present

        providers = [CUDA_PROVIDER, CPU_PROVIDER]
        logger.info("loading ONNX model from %s (providers: %s)", self._onnx_path, providers)
        session = ort.InferenceSession(self._onnx_path, providers=providers)

        model_input = session.get_inputs()[0]
        input_rank = len(model_input.shape)
        detected_temporal = input_rank == TEMPORAL_INPUT_RANK
        if self._temporal_override is not None:
            self._temporal = self._temporal_override
        else:
            self._temporal = detected_temporal

        if input_rank not in (CNN_INPUT_RANK, TEMPORAL_INPUT_RANK):
            raise RuntimeError(
                f"unexpected model input rank {input_rank}; "
                f"expected {CNN_INPUT_RANK} (CNN) or {TEMPORAL_INPUT_RANK} (temporal)"
            )

        self._session = session
        self._input_name = ONNX_INPUT_NAME_TEMPORAL if self._temporal else ONNX_INPUT_NAME_CNN
        logger.info(
            "model loaded: %s, input '%s' rank %d, seq_len %d, coord_dim %d, EPs %s",
            "temporal" if self._temporal else "cnn",
            self._input_name,
            input_rank,
            self._seq_len,
            self._coord_dim,
            session.get_providers(),
        )

        if self._gesture_onnx_path is not None:
            logger.info("loading gesture ONNX model from %s", self._gesture_onnx_path)
            self._gesture_session = ort.InferenceSession(
                self._gesture_onnx_path, providers=providers
            )
            logger.info(
                "gesture model loaded: %d classes, EPs %s",
                len(self._gesture_classes),
                self._gesture_session.get_providers(),
            )

        if self._dynamic_onnx_path is not None:
            logger.info("loading dynamic-gesture ONNX model from %s", self._dynamic_onnx_path)
            self._dynamic_session = ort.InferenceSession(
                self._dynamic_onnx_path, providers=providers
            )
            logger.info(
                "dynamic-gesture model loaded: %d classes, seq_len %d, EPs %s",
                len(self._dynamic_classes),
                self._dynamic_seq_len,
                self._dynamic_session.get_providers(),
            )

        if self._two_hand_onnx_path is not None:
            logger.info("loading two-hand interaction ONNX model from %s", self._two_hand_onnx_path)
            self._two_hand_session = ort.InferenceSession(
                self._two_hand_onnx_path, providers=providers
            )
            logger.info(
                "two-hand model loaded: %d classes, seq_len %d, EPs %s",
                len(TWO_HAND_INTERACTION_CLASSES),
                self._two_hand_seq_len,
                self._two_hand_session.get_providers(),
            )

        if self._pose_provider_name != PROVIDER_CNN:
            # External pose source (mediapipe): build it now (it lazy-loads its own weights
            # on first prediction). The cnn provider needs no object — infer() uses self._session.
            logger.info("building '%s' live pose provider", self._pose_provider_name)
            self._pose_provider = build_pose_provider(
                self._pose_provider_name,
                onnx_path=self._onnx_path,
                coord_dim=self._coord_dim,
                temporal=self._temporal,
                seq_len=self._seq_len,
            )

    def infer_gesture(self, crop_bgr: np.ndarray) -> tuple[str, float] | None:
        """Classify one crop's gesture, returning ``(label, probability)`` or None if disabled.

        Uses the SAME preprocessing and the CNN single-frame path as the pose model, but feeds the
        dedicated gesture session (input ``ONNX_INPUT_NAME_GESTURE``) and never touches the pose
        clip window. The ``gesture_logits`` output is softmaxed (numerically stable) and the argmax
        class name from :data:`~src.contracts.GESTURE_CLASSES` is returned with its probability.

        Args:
            crop_bgr: a ``[CROP_SIZE, CROP_SIZE, 3]`` BGR crop from the localizer.

        Returns:
            ``(gesture_label, probability)`` for the top class, or None if no gesture session.
        """
        if self._gesture_session is None:
            return None

        crop_chw = preprocess_crop(crop_bgr)  # [C, S, S], RGB, [0, 1]
        model_input = crop_chw[np.newaxis, ...]  # [1, C, S, S]
        outputs = self._gesture_session.run(
            [ONNX_OUTPUT_NAME_GESTURE], {ONNX_INPUT_NAME_GESTURE: model_input}
        )
        logits = np.squeeze(np.asarray(outputs[0], dtype=np.float32))
        probabilities = _softmax(logits)
        best_index = int(np.argmax(probabilities))
        return self._gesture_classes[best_index], float(probabilities[best_index])

    def infer_dynamic_gesture(
        self, keypoints_xy: np.ndarray, handedness: str
    ) -> tuple[str, float] | None:
        """Append one frame to this hand's keypoint clip and classify it when the window is full.

        The dynamic recognizer is a temporal keypoint-sequence model: each frame's un-mirrored
        ``(x, y)`` keypoints (flattened to ``2 * NUM_KEYPOINTS``) are pushed into this hand's
        sliding window (``maxlen == dynamic_seq_len``). While the window is not yet full, no
        prediction is made and None is returned. Once full, the window is fed as
        ``[1, T, 2 * NUM_KEYPOINTS]`` (input ``ONNX_INPUT_NAME_DYNAMIC``); the
        ``dynamic_gesture_logits`` output is softmaxed and the argmax class from
        :data:`~src.contracts.DYNAMIC_GESTURE_CLASSES` is returned with its probability.

        Args:
            keypoints_xy: this frame's ``[NUM_KEYPOINTS, 2]`` un-mirrored ``(x, y)`` keypoints.
            handedness: the hand's real handedness, selecting its per-hand window.

        Returns:
            ``(dynamic_gesture_label, probability)`` once the window fills, else None (disabled or
            still warming up).
        """
        if self._dynamic_session is None:
            return None

        window = self._dynamic_windows.setdefault(
            handedness, deque(maxlen=self._dynamic_seq_len)
        )
        window.append(np.asarray(keypoints_xy, dtype=np.float32).reshape(-1))  # [2 * K]
        if len(window) < self._dynamic_seq_len:
            return None

        clip = np.stack(list(window), axis=0)[np.newaxis, ...]  # [1, T, 2 * K]
        outputs = self._dynamic_session.run(
            [ONNX_OUTPUT_NAME_DYNAMIC], {ONNX_INPUT_NAME_DYNAMIC: clip}
        )
        logits = np.squeeze(np.asarray(outputs[0], dtype=np.float32))
        probabilities = _softmax(logits)
        best_index = int(np.argmax(probabilities))
        return self._dynamic_classes[best_index], float(probabilities[best_index])

    def infer_two_hand_interaction(
        self,
        left_keypoints_frame: np.ndarray | None,
        right_keypoints_frame: np.ndarray | None,
        frame_size: tuple[int, int],
    ) -> tuple[str, float] | None:
        """Push one matched L+R frame into the pair window and classify when it is full.

        The learned two-hand model is opt-in: this returns None when its session is unset, leaving
        the rule-based controller in charge. When set, each matched frame is encoded as a
        ``[TWO_HAND_FEATURE_DIM]`` vector ``[left 21*(x, y) || right 21*(x, y)]`` of FULL-FRAME
        pixel coordinates normalized by the frame diagonal ``sqrt(W^2 + H^2)``; an absent hand
        contributes its 42 zeros. The vector is appended to the per-PAIR sliding window
        (``maxlen == two_hand_seq_len``); while the window is not yet full, None is returned. Once
        full, it is fed as ``[1, T, TWO_HAND_FEATURE_DIM]`` (input ``ONNX_INPUT_NAME_TWO_HAND``);
        the ``two_hand_interaction_logits`` output is softmaxed and the argmax class from
        :data:`~src.contracts.TWO_HAND_INTERACTION_CLASSES` is returned with its probability. The
        ``"none"`` class (index 0) is surfaced as a real ``(name, prob)`` here; the caller maps it
        to ``None`` so no two-hand verb is emitted.

        Args:
            left_keypoints_frame: the left hand's ``[NUM_KEYPOINTS, 2]`` full-frame pixel keypoints,
                or None when the left hand is absent in this frame.
            right_keypoints_frame: the right hand's ``[NUM_KEYPOINTS, 2]`` full-frame keypoints, or
                None when the right hand is absent.
            frame_size: the source ``(width, height)`` in pixels, for the diagonal normalizer.

        Returns:
            ``(class_name, probability)`` once the window fills, else None (disabled or warming up).
        """
        if self._two_hand_session is None:
            return None

        width, height = frame_size
        diagonal = float(np.hypot(float(width), float(height)))
        if diagonal <= 0.0:
            raise ValueError(f"frame diagonal must be > 0; got {frame_size}")

        frame_vector = np.zeros(TWO_HAND_FEATURE_DIM, dtype=np.float32)
        if left_keypoints_frame is not None:
            left_flat = np.asarray(left_keypoints_frame, dtype=np.float32).reshape(-1)
            frame_vector[:TWO_HAND_PER_HAND_DIM] = left_flat / diagonal
        if right_keypoints_frame is not None:
            right_flat = np.asarray(right_keypoints_frame, dtype=np.float32).reshape(-1)
            frame_vector[TWO_HAND_PER_HAND_DIM:] = right_flat / diagonal

        self._two_hand_window.append(frame_vector)
        if len(self._two_hand_window) < self._two_hand_seq_len:
            return None

        clip = np.stack(list(self._two_hand_window), axis=0)[np.newaxis, ...]  # [1, T, 84]
        outputs = self._two_hand_session.run(
            [ONNX_OUTPUT_NAME_TWO_HAND], {ONNX_INPUT_NAME_TWO_HAND: clip}
        )
        logits = np.squeeze(np.asarray(outputs[0], dtype=np.float32))
        probabilities = _softmax(logits)
        best_index = int(np.argmax(probabilities))
        return TWO_HAND_INTERACTION_CLASSES[best_index], float(probabilities[best_index])

    def detect_interaction(
        self,
        keypoints_xy: np.ndarray,
        handedness: str,
        pinch_point_frame: tuple[float, float],
        frame_size: tuple[int, int],
        keypoints_z: np.ndarray | None = None,
    ) -> tuple[str, float] | None:
        """Feed this hand's per-frame keypoints + FRAME-space pinch point to its detector.

        The rule-based :class:`~src.interaction.pinch_detector.SingleHandInteractionDetector` is
        per-hand (created lazily on first sighting) so each hand keeps an independent frame-space
        trajectory and pinch/click state machine. Disabled (returns None) when
        ``enable_interaction`` is False.

        When a provider supplies per-joint depth (``keypoints_z``) AND the detector's ``add_frame``
        accepts the optional ``keypoints_z`` kwarg (a sibling unit is adding it), the depth is
        passed through for the 3D pinch hook; otherwise the 2D call is used unchanged. The kwarg
        support is probed once via :func:`inspect.signature` and cached, so a genuine ``TypeError``
        raised *inside* ``add_frame`` is never silently swallowed.

        Args:
            keypoints_xy: this frame's ``[NUM_KEYPOINTS, 2]`` un-mirrored crop-relative keypoints
                (the crop-intrinsic pinch DISTANCE gate consumes these).
            handedness: the hand's real handedness, selecting its per-hand detector.
            pinch_point_frame: thumb/index midpoint mapped to FULL-FRAME pixel ``(x, y)`` — the
                quantity that actually moves as the hand drags across the image.
            frame_size: ``(width, height)`` of the source frame for diagonal normalization.
            keypoints_z: optional ``[NUM_KEYPOINTS]`` per-joint relative depth for the 3D hook.

        Returns:
            ``(interaction_name, value)`` from the detector, or None when interaction is disabled.
        """
        if not self._enable_interaction:
            return None
        detector = self._interaction_detectors.setdefault(
            handedness, SingleHandInteractionDetector()
        )
        if keypoints_z is not None and self._add_frame_accepts_z(detector):
            detector.add_frame(  # type: ignore[call-arg]
                keypoints_xy, pinch_point_frame, frame_size, keypoints_z=keypoints_z
            )
        else:
            detector.add_frame(keypoints_xy, pinch_point_frame, frame_size)
        return detector.detect()

    def _add_frame_accepts_z(self, detector: SingleHandInteractionDetector) -> bool:
        """Return whether the detector's ``add_frame`` accepts the optional ``keypoints_z`` kwarg.

        Probed once with :func:`inspect.signature` and cached: feature-checking up front (rather
        than a try/except around the call) avoids swallowing a real ``TypeError`` from inside a
        future ``add_frame`` body and masking a bug.
        """
        if self._detector_accepts_z is None:
            import inspect

            parameters = inspect.signature(detector.add_frame).parameters
            self._detector_accepts_z = "keypoints_z" in parameters
        return self._detector_accepts_z

    def infer(self, crop_bgr: np.ndarray, handedness: str = DEFAULT_HANDEDNESS) -> list[float]:
        """Run the model on one incoming crop and return the last frame's flattened keypoints.

        For the CNN this is a single ``[1, C, S, S]`` forward pass. For temporal models the crop is
        appended to this hand's sliding window of the last ``seq_len`` crops; the window is
        left-padded by repeating its first entry until it fills, fed as ``[1, seq_len, C, S, S]``,
        and only the last timestep's keypoints are returned. Left and Right keep separate windows.

        Left-hand support reuses the right-hand-only pose model: when ``handedness == "Left"`` the
        crop is horizontally flipped before preprocessing, and the predicted keypoints' x are
        un-mirrored (``x -> MIRROR_ORIGIN - x``) so the returned coordinates are in the hand's true
        (un-flipped) model space. y (and any z) are untouched.

        Args:
            crop_bgr: a ``[CROP_SIZE, CROP_SIZE, 3]`` BGR crop from the localizer.
            handedness: ``"Right"`` (default) or ``"Left"``; only ``"Left"`` triggers the mirror.

        Returns:
            ``NUM_KEYPOINTS * coord_dim`` flattened keypoint floats for the current frame, in the
            hand's true (un-mirrored) normalized model space.

        Raises:
            RuntimeError: if the model has not been loaded yet.
        """
        if self._session is None:
            raise RuntimeError("model not loaded; call load_model() before infer()")

        is_left = handedness == LEFT_HANDEDNESS
        oriented_crop = crop_bgr[:, ::-1, :] if is_left else crop_bgr  # mirror left -> right
        crop_chw = preprocess_crop(oriented_crop)  # [C, S, S], RGB, [0, 1]
        # Temporal: [1, seq_len, C, S, S] clip; CNN: [1, C, S, S] single frame.
        model_input = (
            self._build_clip(crop_chw, handedness)
            if self._temporal
            else crop_chw[np.newaxis, ...]
        )

        outputs = self._session.run([ONNX_OUTPUT_NAME], {self._input_name: model_input})
        raw_output = outputs[0]
        last_frame = self._select_last_frame(raw_output)
        keypoints = postprocess_keypoints(last_frame, self._coord_dim)
        if is_left:
            keypoints = self._unmirror_keypoints_x(keypoints)
        return keypoints

    def _infer_external(
        self, crop_bgr: np.ndarray, handedness: str
    ) -> tuple[list[float], np.ndarray | None]:
        """Run the external pose provider on one crop with the SAME left-mirror handling as infer.

        A left hand's crop is horizontally flipped before the provider sees it and the predicted x
        are un-mirrored afterwards (``x -> MIRROR_ORIGIN - x``), exactly like the inline ONNX path,
        so Left/Right share one model. The provider returns crop-relative ``[NUM_KEYPOINTS, 2]`` and
        an optional ``[NUM_KEYPOINTS]`` depth; the flat keypoint list is built to ``coord_dim`` (z
        folded in when ``coord_dim == 3``, else zero-padded), and the per-hand depth is returned for
        the 3D pinch hook (un-mirroring never touches z).

        Args:
            crop_bgr: a ``[CROP_SIZE, CROP_SIZE, 3]`` BGR crop from the localizer.
            handedness: ``"Right"`` (default) or ``"Left"``; only ``"Left"`` triggers the mirror.

        Returns:
            ``(flat_keypoints, keypoints_z)`` where ``flat_keypoints`` has length
            ``NUM_KEYPOINTS * coord_dim`` and ``keypoints_z`` is ``[NUM_KEYPOINTS]`` or ``None``.

        Raises:
            RuntimeError: if the external provider has not been built (``load_model`` not called).
        """
        if self._pose_provider is None:
            raise RuntimeError("pose provider not built; call load_model() before inference")

        is_left = handedness == LEFT_HANDEDNESS
        oriented_crop = crop_bgr[:, ::-1, :] if is_left else crop_bgr  # mirror left -> right
        keypoints_xy, keypoints_z = self._pose_provider.predict_crop(  # type: ignore[attr-defined]
            np.ascontiguousarray(oriented_crop)
        )
        keypoints_xy = np.asarray(keypoints_xy, dtype=np.float64).reshape(
            NUM_KEYPOINTS, MIN_COORD_DIM
        )
        if is_left:
            keypoints_xy[:, 0] = MIRROR_ORIGIN - keypoints_xy[:, 0]  # un-mirror x only

        depth = None
        if keypoints_z is not None:
            depth = np.asarray(keypoints_z, dtype=np.float64).reshape(NUM_KEYPOINTS)

        flat = np.zeros((NUM_KEYPOINTS, self._coord_dim), dtype=np.float64)
        flat[:, :MIN_COORD_DIM] = keypoints_xy
        if self._coord_dim == MAX_COORD_DIM and depth is not None:
            flat[:, MIN_COORD_DIM] = depth
        return [float(value) for value in flat.reshape(-1)], depth

    def _unmirror_keypoints_x(self, keypoints: list[float]) -> list[float]:
        """Un-mirror every keypoint's x (``x -> MIRROR_ORIGIN - x``); y (and z) are left unchanged.

        x is the first coordinate of each ``coord_dim``-sized stride in the flat list, so indices
        ``0, coord_dim, 2 * coord_dim, ...`` are flipped about ``MIRROR_ORIGIN`` (= 1.0).
        """
        unmirrored = list(keypoints)
        for index in range(0, len(unmirrored), self._coord_dim):
            unmirrored[index] = MIRROR_ORIGIN - unmirrored[index]
        return unmirrored

    def _build_clip(self, crop_chw: np.ndarray, handedness: str = DEFAULT_HANDEDNESS) -> np.ndarray:
        """Append a crop and assemble this hand's left-padded clip ``[1, T, C, S, S]``.

        The sliding window is per-hand (keyed by ``handedness``) and created lazily on first
        sighting so Left and Right hands stay temporally independent.
        """
        window = self._clip_windows.setdefault(handedness, deque(maxlen=self._seq_len))
        window.append(crop_chw)
        frames = list(window)
        if len(frames) < self._seq_len:
            pad_count = self._seq_len - len(frames)
            frames = [frames[0]] * pad_count + frames
        clip = np.stack(frames, axis=0)  # [T, C, S, S]
        return clip[np.newaxis, ...]  # [1, T, C, S, S]

    def _select_last_frame(self, raw_output: np.ndarray) -> np.ndarray:
        """Slice the model output down to the single emitted frame ``[..., 21, D]``.

        CNN output is ``[B, 21, D]`` (no time axis). Temporal output is ``[B, T, 21, D]``; the last
        timestep is taken. The batch axis is size 1 either way.
        """
        if self._temporal and raw_output.ndim == TEMPORAL_INPUT_RANK - 1:
            return raw_output[:, -1, ...]  # [B, T, 21, D] -> [B, 21, D]
        return raw_output

    # ----------------------------------------------------------------------------------------- #
    # Async run loop + WebSocket fan-out                                                        #
    # ----------------------------------------------------------------------------------------- #
    def run(self) -> None:
        """Load the model and run the worker until :meth:`stop` (or a control STOP) fires."""
        self.load_model()
        if self._enable_control:
            self._start_heartbeat()
        try:
            asyncio.run(self._serve())
        finally:
            self._heartbeat_stop.set()

    async def _serve(self) -> None:
        """Bind the WebSocket server and pump inference results to clients until stopped."""
        import websockets

        self._loop = asyncio.get_running_loop()
        self._infer_thread = threading.Thread(
            target=self._inference_loop, name="infer-zmq", daemon=True
        )
        self._infer_thread.start()

        logger.info("WebSocket server binding on ws://%s:%d", self._ws_host, self._ws_port)
        async with websockets.serve(self._handle_client, self._ws_host, self._ws_port):
            await self._wait_for_stop()
        logger.info("WebSocket server closed")

    async def _wait_for_stop(self) -> None:
        """Sleep until the stop event is set, checking periodically so shutdown is prompt."""
        while not self._stop_event.is_set():
            await asyncio.sleep(ZMQ_POLL_TIMEOUT_MS / 1000.0)

    async def _handle_client(self, connection: ws_server.ServerConnection) -> None:
        """Register a browser client and hold the connection open until it disconnects."""
        self._clients.add(connection)
        logger.info("client connected (%d total)", len(self._clients))
        try:
            await connection.wait_closed()
        finally:
            self._clients.discard(connection)
            logger.info("client disconnected (%d total)", len(self._clients))

    async def _broadcast(self, payload_json: str) -> None:
        """Send one JSON payload to every connected client, dropping any that error out."""
        import websockets

        if not self._clients:
            return
        dead: set[ws_server.ServerConnection] = set()
        for connection in list(self._clients):
            try:
                await connection.send(payload_json)
            except websockets.exceptions.WebSocketException as exc:
                logger.debug("dropping client on send error: %s", exc)
                dead.add(connection)
        self._clients -= dead

    def _emit(self, message: KeypointMessage) -> None:
        """Schedule a keypoint payload for broadcast on the asyncio loop from any thread.

        Guards against non-finite values before serialization. A bare ``NaN`` / ``Infinity`` token
        (which ``json.dumps`` emits by default) is rejected by the browser's strict ``JSON.parse``,
        which silently drops the WHOLE frame — and the hand skeleton with it. So:

        * non-finite ``keypoints`` (un-drawable) → log and drop the frame;
        * a non-finite required scalar (``confidence`` / ``ts``) → log and drop the frame;
        * a non-finite optional scalar (e.g. an ``interaction_value`` from a degenerate division) →
          log and omit just that field, so the skeleton still renders.

        ``allow_nan=False`` is then a belt-and-braces assertion that the payload is valid JSON.
        """
        import json
        import math

        loop = self._loop
        if loop is None or loop.is_closed():
            return

        keypoints = message.get("keypoints")
        if keypoints is not None and not all(math.isfinite(value) for value in keypoints):
            logger.warning(
                "dropping frame: non-finite keypoints (handedness=%s)", message.get("handedness")
            )
            return

        required_float_keys = ("confidence", "ts")
        for key in required_float_keys:
            value = message.get(key)
            if isinstance(value, float) and not math.isfinite(value):
                logger.warning("dropping frame: non-finite required field %r", key)
                return

        bad_optional = [
            key
            for key, value in message.items()
            if key not in required_float_keys
            and isinstance(value, float)
            and not math.isfinite(value)
        ]
        if bad_optional:
            logger.warning(
                "omitting non-finite optional field(s) %s to keep the frame renderable",
                bad_optional,
            )
            message = {  # type: ignore[assignment]
                key: value for key, value in message.items() if key not in bad_optional
            }

        payload_json = json.dumps(message, allow_nan=False)
        asyncio.run_coroutine_threadsafe(self._broadcast(payload_json), loop)

    # ----------------------------------------------------------------------------------------- #
    # ZMQ SUB inference loop (background thread)                                                 #
    # ----------------------------------------------------------------------------------------- #
    def _inference_loop(self) -> None:
        """Poll the crop SUB socket, run inference, and emit keypoint payloads until stopped."""
        import zmq

        from src.localize.hand_localizer import decode_crop_message  # lazy sibling-unit import

        context = zmq.Context.instance()
        sub_socket = context.socket(zmq.SUB)
        sub_socket.setsockopt(zmq.LINGER, SOCKET_LINGER_MS)
        sub_socket.setsockopt_string(zmq.SUBSCRIBE, "")
        sub_socket.connect(self._crop_endpoint)
        logger.info("subscribed to crops on %s", self._crop_endpoint)

        poller = zmq.Poller()
        poller.register(sub_socket, zmq.POLLIN)
        consecutive_errors = 0
        try:
            while not self._stop_event.is_set():
                events = dict(poller.poll(ZMQ_POLL_TIMEOUT_MS))
                if sub_socket not in events:
                    continue
                parts = sub_socket.recv_multipart()
                try:
                    self._process_crop_message(parts, decode_crop_message)
                except Exception:  # one bad frame or provider must not kill the worker thread
                    consecutive_errors += 1
                    if consecutive_errors == 1 or consecutive_errors % 100 == 0:
                        logger.exception(
                            "error processing crop (#%d); skipping frame and continuing",
                            consecutive_errors,
                        )
                else:
                    consecutive_errors = 0
        finally:
            poller.unregister(sub_socket)
            sub_socket.close(linger=SOCKET_LINGER_MS)
            logger.info("crop subscriber closed")

    def _process_crop_message(
        self,
        parts: list[bytes],
        decode_crop_message: object,
    ) -> None:
        """Decode one crop message, run inference, and emit the keypoint payload.

        ``decode_crop_message`` is the localizer's wire decoder; it returns the 7-tuple
        ``(crop_bytes, handedness, confidence, timestamp, crop_box, frame_width, frame_height)``
        where ``crop_bytes`` is the JPEG-encoded crop payload and ``crop_box`` is this hand's
        ``(left, top, right, bottom)`` source-frame position in pixels. We ``cv2.imdecode`` those
        bytes to a BGR ndarray before inference (mirroring how the localizer decodes frame bytes in
        ``hand_localizer.py``); ``np.asarray(jpeg_bytes)`` would yield a 0-d array that
        ``preprocess_crop`` rejects. The ``crop_box`` + frame size carry each hand's real frame
        placement through to the WebSocket payload and let the interaction set be computed in FRAME
        space. Decode/inference failures are logged and skipped so one bad frame never wedges the
        worker.
        """
        import cv2  # lazy: module imports cleanly and the pure helpers stay cv2-free

        try:
            decoded = decode_crop_message(parts)  # type: ignore[operator]
            crop_bytes, handedness, confidence, timestamp, crop_box, frame_width, frame_height = (
                decoded
            )
        except (ValueError, TypeError) as exc:
            logger.warning("dropping malformed crop message: %s", exc)
            return
        crop_bgr = cv2.imdecode(np.frombuffer(crop_bytes, np.uint8), cv2.IMREAD_COLOR)
        if crop_bgr is None:
            logger.warning("cv2.imdecode returned None for crop payload; dropping crop")
            return
        hand = str(handedness)
        crop_box = (int(crop_box[0]), int(crop_box[1]), int(crop_box[2]), int(crop_box[3]))
        frame_size = (int(frame_width), int(frame_height))
        keypoints_z: np.ndarray | None = None
        try:
            if self._pose_provider_name == PROVIDER_CNN:
                keypoints = self.infer(crop_bgr, hand)
            else:
                keypoints, keypoints_z = self._infer_external(crop_bgr, hand)
        except (ValueError, RuntimeError) as exc:
            logger.warning("inference failed on a crop; skipping: %s", exc)
            return

        # Per-hand One-Euro temporal smoothing of the flat keypoints BEFORE anything downstream
        # (frame-space pinch point, dynamic recognizer, interaction, emit) sees them, so the whole
        # pipeline reads jitter-suppressed coordinates. Disabled when --no-smoothing is passed.
        keypoints = self._smooth_keypoints(keypoints, hand, float(timestamp))

        # Per-frame, un-mirrored crop-relative (x, y) keypoints feed the dynamic recognizer and the
        # crop-intrinsic pinch-distance gate; the FRAME-space pinch point drives drag / two-hand.
        keypoints_xy = keypoints_xy_from_flat(keypoints, self._coord_dim)
        pinch_point_frame = _frame_space_pinch_point(keypoints_xy, crop_box)
        keypoints_frame = _frame_space_keypoints(keypoints_xy, crop_box)

        gesture, gesture_confidence = self._run_static_gesture(crop_bgr)
        dynamic_gesture, dynamic_gesture_confidence = self._run_dynamic_gesture(keypoints_xy, hand)
        interaction, interaction_value = self._run_interaction(
            keypoints_xy, hand, pinch_point_frame, frame_size, keypoints_z
        )
        two_hand_interaction, two_hand_value = self._run_two_hand(
            hand, pinch_point_frame, float(timestamp), frame_size, keypoints_frame
        )

        message = build_keypoint_message(
            keypoints=keypoints,
            handedness=hand,
            confidence=float(confidence),
            ts=float(timestamp),
            gesture=gesture,
            gesture_confidence=gesture_confidence,
            dynamic_gesture=dynamic_gesture,
            dynamic_gesture_confidence=dynamic_gesture_confidence,
            interaction=interaction,
            interaction_value=interaction_value,
            crop_box=crop_box,
            frame_width=frame_size[0],
            frame_height=frame_size[1],
            two_hand_interaction=two_hand_interaction,
            two_hand_value=two_hand_value,
        )
        self._emit(message)

    def _smooth_keypoints(
        self, keypoints: list[float], handedness: str, timestamp: float
    ) -> list[float]:
        """One-Euro smooth this hand's flat keypoints at ``timestamp``; pass-through when disabled.

        The per-hand :class:`~src.interaction.smoothing.KeypointSmoother` is created lazily (keyed
        by handedness, matching ``coord_dim``) so Left and Right keep independent filter state. The
        first frame for a hand is returned unchanged (the 1€ filter has no history yet); subsequent
        frames lag toward new values, killing jitter. Returns a new flat list of the same length.
        """
        if not self._enable_smoothing:
            return keypoints
        smoother = self._smoothers.get(handedness)
        if smoother is None:
            smoother = KeypointSmoother(num_keypoints=NUM_KEYPOINTS, coord_dim=self._coord_dim)
            self._smoothers[handedness] = smoother
        flat = np.asarray(keypoints, dtype=np.float64)
        smoothed = smoother.smooth(flat, timestamp)
        return [float(value) for value in smoothed]

    def _run_static_gesture(self, crop_bgr: np.ndarray) -> tuple[str | None, float | None]:
        """Run the optional static gesture classifier, swallowing per-frame inference errors."""
        if self._gesture_session is None:
            return None, None
        try:
            result = self.infer_gesture(crop_bgr)
        except (ValueError, RuntimeError) as exc:
            logger.warning("gesture inference failed on a crop; skipping gesture: %s", exc)
            return None, None
        if result is None:
            return None, None
        return result

    def _run_dynamic_gesture(
        self, keypoints_xy: np.ndarray, handedness: str
    ) -> tuple[str | None, float | None]:
        """Run the optional dynamic recognizer for one hand, swallowing per-frame errors."""
        if self._dynamic_session is None:
            return None, None
        try:
            result = self.infer_dynamic_gesture(keypoints_xy, handedness)
        except (ValueError, RuntimeError) as exc:
            logger.warning("dynamic-gesture inference failed; skipping dynamic gesture: %s", exc)
            return None, None
        if result is None:
            return None, None
        return result

    def _run_interaction(
        self,
        keypoints_xy: np.ndarray,
        handedness: str,
        pinch_point_frame: tuple[float, float],
        frame_size: tuple[int, int],
        keypoints_z: np.ndarray | None = None,
    ) -> tuple[str | None, float | None]:
        """Run the optional single-hand frame-space interaction detector, swallowing errors."""
        if not self._enable_interaction:
            return None, None
        try:
            result = self.detect_interaction(
                keypoints_xy, handedness, pinch_point_frame, frame_size, keypoints_z
            )
        except (ValueError, RuntimeError) as exc:
            logger.warning("interaction detection failed; skipping interaction: %s", exc)
            return None, None
        if result is None:
            return None, None
        return result

    def _run_two_hand(
        self,
        handedness: str,
        pinch_point_frame: tuple[float, float],
        timestamp: float,
        frame_size: tuple[int, int],
        keypoints_frame: np.ndarray,
    ) -> tuple[str | None, float | None]:
        """Fuse this hand's observation with the other hand's same-timestamp one, if any.

        Records ``(pinch_point_frame, is_pinching, timestamp, keypoints_frame)`` for this hand, then
        — only when the OTHER hand already has an observation with the SAME timestamp — resolves a
        two-hand verb from the matched pair. The result is attached to THIS (second-arriving) hand's
        message; single-hand frames (the partner missing or a stale timestamp) yield
        ``(None, None)`` and never spuriously fire.

        Two backends resolve the verb:

        * **Learned model (opt-in)** — when ``self._two_hand_session`` is set, the matched
          left/right full-frame keypoints feed :meth:`infer_two_hand_interaction`, which maintains
          the per-pair sliding window and returns the argmax class; the ``"none"`` class maps to
          ``(None, None)``.
        * **Rule-based controller (default)** — when no learned session is set, behaviour is exactly
          as before: the shared
          :class:`~src.interaction.pinch_detector.TwoHandInteractionController` is updated with both
          hands and queried. The controller clears its buffer on any non-both-pinching frame, so we
          call :meth:`update` once per matched pair, never with a ``None`` side.
        """
        if not self._enable_interaction:
            return None, None

        detector = self._interaction_detectors.get(handedness)
        is_pinching = bool(detector.is_pinching) if detector is not None else False
        self._last_hand_obs[handedness] = (
            pinch_point_frame,
            is_pinching,
            timestamp,
            keypoints_frame,
        )

        other = LEFT_HANDEDNESS if handedness == DEFAULT_HANDEDNESS else DEFAULT_HANDEDNESS
        other_obs = self._last_hand_obs.get(other)
        if other_obs is None or other_obs[2] != timestamp:
            return None, None

        this_keypoints = keypoints_frame
        other_keypoints = other_obs[3]
        left_keypoints = other_keypoints if handedness == DEFAULT_HANDEDNESS else this_keypoints
        right_keypoints = this_keypoints if handedness == DEFAULT_HANDEDNESS else other_keypoints

        if self._two_hand_session is not None:
            try:
                result = self.infer_two_hand_interaction(
                    left_keypoints, right_keypoints, frame_size
                )
            except (ValueError, RuntimeError) as exc:
                logger.warning("learned two-hand inference failed; skipping two-hand: %s", exc)
                return None, None
            if result is None:
                return None, None
            name, value = result
            if name == TWO_HAND_NONE_CLASS:
                return None, None
            return name, value

        this_side = (pinch_point_frame, is_pinching)
        other_side = (other_obs[0], other_obs[1])
        left_side = other_side if handedness == DEFAULT_HANDEDNESS else this_side
        right_side = this_side if handedness == DEFAULT_HANDEDNESS else other_side
        try:
            self._two_hand_controller.update(
                left=left_side, right=right_side, frame_size=frame_size
            )
            result = self._two_hand_controller.detect()
        except (ValueError, RuntimeError) as exc:
            logger.warning("two-hand detection failed; skipping two-hand: %s", exc)
            return None, None
        name, value = result
        if name == INTERACTION_NONE:
            return None, None
        return name, value

    # ----------------------------------------------------------------------------------------- #
    # Graceful shutdown                                                                         #
    # ----------------------------------------------------------------------------------------- #
    def stop(self) -> None:
        """Signal the inference loop, the asyncio server, and the heartbeat to stop. Idempotent."""
        with self._stop_lock:
            if self._stopping:
                return
            self._stopping = True

        logger.info("stopping pose worker")
        self._stop_event.set()
        self._heartbeat_stop.set()

        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(lambda: None)  # wake the loop so _wait_for_stop returns

        infer_thread = self._infer_thread
        if (
            infer_thread is not None
            and infer_thread.is_alive()
            and threading.current_thread() is not infer_thread
        ):
            infer_thread.join(timeout=HEARTBEAT_PERIOD_S + 1.0)
        logger.info("pose worker stopped")

    # ----------------------------------------------------------------------------------------- #
    # Control / heartbeat (optional, robust Lazy-Pirate REQ client)                             #
    # ----------------------------------------------------------------------------------------- #
    def _start_heartbeat(self) -> None:
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, name="infer-heartbeat", daemon=True
        )
        self._heartbeat_thread.start()

    def _open_req_socket(self, context: zmq.Context) -> zmq.Socket:
        import zmq

        socket = context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, SOCKET_LINGER_MS)
        socket.setsockopt(zmq.RCVTIMEO, HEARTBEAT_RECV_TIMEOUT_MS)
        socket.connect(self._control_endpoint)
        return socket

    def _heartbeat_loop(self) -> None:
        """Send HEARTBEAT to the orchestrator and honor STOP, surviving an absent orchestrator.

        Lazy Pirate: REQ is strict send->recv lockstep, so on a recv timeout we discard and recreate
        the socket rather than wedge it. Owns its own REQ socket exclusively.
        """
        import zmq

        context = zmq.Context.instance()
        socket = self._open_req_socket(context)
        heartbeat = encode_control_message(ControlCommand.HEARTBEAT, stage=STAGE_NAME)
        try:
            while not self._heartbeat_stop.wait(HEARTBEAT_PERIOD_S):
                try:
                    socket.send(heartbeat)
                    reply = socket.recv()
                except zmq.ZMQError as exc:
                    logger.debug("heartbeat send/recv failed; recreating socket: %s", exc)
                    socket.close(linger=SOCKET_LINGER_MS)
                    socket = self._open_req_socket(context)
                    continue
                if self._handle_control_reply(reply):
                    break
        finally:
            socket.close(linger=SOCKET_LINGER_MS)

    def _handle_control_reply(self, reply: bytes) -> bool:
        """Act on an orchestrator reply. Returns ``True`` if the worker should stop."""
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
# Entry point                                                                                    #
# --------------------------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the pose worker."""
    parser = argparse.ArgumentParser(
        description="ONNX Runtime hand-pose worker hosting the browser WebSocket."
    )
    parser.add_argument(
        "--onnx",
        required=True,
        help="path to the exported model, e.g. checkpoints/<model>/model.onnx",
    )
    parser.add_argument(
        "--temporal",
        action="store_true",
        help="force temporal (clip) mode; by default the model rank is auto-detected",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=DEFAULT_SEQ_LEN,
        help="sliding-window clip length for temporal models",
    )
    parser.add_argument(
        "--coord-dim",
        type=int,
        default=DEFAULT_COORD_DIM,
        help="keypoint coordinate dimension D (2 or 3)",
    )
    parser.add_argument(
        "--gesture-onnx",
        default=None,
        help="optional path to an exported gesture-classifier .onnx; omit for pose-only output",
    )
    parser.add_argument(
        "--dynamic-onnx",
        default=None,
        help="optional path to an exported dynamic (temporal keypoint-sequence) gesture .onnx",
    )
    parser.add_argument(
        "--dynamic-seq-len",
        type=int,
        default=DEFAULT_DYNAMIC_SEQ_LEN,
        help="keypoint-clip length fed to the dynamic-gesture model and the interaction detector",
    )
    parser.add_argument(
        "--two-hand-onnx",
        default=None,
        help=(
            "optional path to a learned two-hand interaction .onnx; when given it replaces the "
            "rule-based two-hand controller (which is the default when this is omitted)"
        ),
    )
    parser.add_argument(
        "--two-hand-seq-len",
        type=int,
        default=DEFAULT_TWO_HAND_SEQ_LEN,
        help="keypoint-clip length fed to the learned two-hand interaction model",
    )
    parser.add_argument(
        "--no-interaction",
        action="store_true",
        help="disable the rule-based single- and two-hand interaction detectors (on by default)",
    )
    parser.add_argument(
        "--pose-provider",
        choices=LIVE_PROVIDER_NAMES,
        default=PROVIDER_CNN,
        help="live pose source: cnn (default, the inline ONNX path) or mediapipe",
    )
    parser.add_argument(
        "--no-smoothing",
        action="store_true",
        help="disable per-hand One-Euro temporal keypoint smoothing (on by default)",
    )
    parser.add_argument("--ws-host", default=WEBSOCKET_HOST, help="WebSocket bind host")
    parser.add_argument("--ws-port", type=int, default=WEBSOCKET_PORT, help="WebSocket bind port")
    parser.add_argument(
        "--no-control",
        action="store_true",
        help="disable the orchestrator heartbeat client",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the pose worker from the command line."""
    import signal
    from types import FrameType

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    worker = PoseWorker(
        onnx_path=args.onnx,
        temporal=args.temporal or None,
        seq_len=args.seq_len,
        coord_dim=args.coord_dim,
        ws_host=args.ws_host,
        ws_port=args.ws_port,
        enable_control=not args.no_control,
        gesture_onnx_path=args.gesture_onnx,
        dynamic_onnx_path=args.dynamic_onnx,
        dynamic_seq_len=args.dynamic_seq_len,
        two_hand_onnx_path=args.two_hand_onnx,
        two_hand_seq_len=args.two_hand_seq_len,
        enable_interaction=not args.no_interaction,
        pose_provider=args.pose_provider,
        enable_smoothing=not args.no_smoothing,
    )

    def _handle_signal(signum: int, _frame: FrameType | None) -> None:
        logger.info("received signal %s; shutting down", signum)
        worker.stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    worker.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
