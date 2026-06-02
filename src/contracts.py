"""Single source of truth shared across every process in the HOT3D hand-pose pipeline.

This module is dependency-light (stdlib + numpy only) on purpose: it is imported by the
PyTorch training code, the GStreamer capture process, the MediaPipe localizer, the ONNX-Runtime
pose worker, the WebSocket bridge, and the orchestrator. It must therefore NEVER import torch,
mediapipe, or any model code. In particular ``src/models/base.py`` may import constants from this
module, but this module must not import from ``src.models`` (no circular dependency).

Socket topology (one coherent scheme — every endpoint has exactly one binder)
----------------------------------------------------------------------------
Data plane (ZeroMQ PUB/SUB, frames flow downstream):

* ``CAPTURE_PUB_ENDPOINT`` (tcp 5555): the **capture** process BINDS a PUB socket and publishes
  JPEG frames + timestamp. The **localizer** CONNECTS a SUB socket to it.
* ``CROP_PUB_ENDPOINT`` (tcp 5557): the **localizer** BINDS a PUB socket and publishes
  right-hand crops. The **pose worker** CONNECTS a SUB socket to it.
* ``WEBSOCKET_HOST`` / ``WEBSOCKET_PORT`` (ws 8765): the **pose worker** (or its Python bridge)
  BINDS the WebSocket server; the browser front-end dials it as a client.
* ``WEB_PAGE_PORT`` (http 8000): a static file server hosts the front-end page.

Control plane (ZeroMQ REQ/REP, health + lifecycle):

* ``CONTROL_ENDPOINT`` (tcp 5556): the **orchestrator** BINDS a REP socket. Each pipeline stage
  CONNECTS a REQ socket and sends START / STOP / STATUS / HEARTBEAT control messages; the
  orchestrator replies. This is the orchestrator's own control plane and is independent of the
  data-plane endpoints above.

Summary of who binds what (each endpoint bound by exactly one process):

    5555 PUB  -> capture binds      | localizer connects (SUB)
    5557 PUB  -> localizer binds    | pose worker connects (SUB)
    8765 WS   -> pose worker binds  | browser connects (client)
    5556 REP  -> orchestrator binds | every stage connects (REQ)
    8000 HTTP -> web page server binds
"""

from __future__ import annotations

import json
from enum import Enum
from typing import TypedDict

import numpy as np

# --------------------------------------------------------------------------------------------- #
# IPC endpoints (named constants — never re-typed inline anywhere else)                          #
# --------------------------------------------------------------------------------------------- #
CAPTURE_PUB_ENDPOINT: str = "tcp://127.0.0.1:5555"
CROP_PUB_ENDPOINT: str = "tcp://127.0.0.1:5557"
CONTROL_ENDPOINT: str = "tcp://127.0.0.1:5556"
WEBSOCKET_HOST: str = "0.0.0.0"
WEBSOCKET_PORT: int = 8765
WEB_PAGE_PORT: int = 8000

# --------------------------------------------------------------------------------------------- #
# Canonical 21-keypoint layout (MediaPipe-Hands ordering — the single definition)               #
# --------------------------------------------------------------------------------------------- #
NUM_KEYPOINTS: int = 21

KEYPOINT_NAMES: tuple[str, ...] = (
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_FINGER_MCP",
    "INDEX_FINGER_PIP",
    "INDEX_FINGER_DIP",
    "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP",
    "MIDDLE_FINGER_PIP",
    "MIDDLE_FINGER_DIP",
    "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP",
    "RING_FINGER_PIP",
    "RING_FINGER_DIP",
    "RING_FINGER_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP",
)

# Skeleton edges as (parent_idx, child_idx). This is the wrist-hub topology pinned in
# handgesture-train/SKILL.md ("wrist -> {1,5,9,13,17}; each finger chain MCP->PIP->DIP->TIP")
# and consumed verbatim by ``bone_loss`` in model-architectures.md. 20 edges total. It is used
# for the overlay skeleton and the optional bone-length consistency loss. ``src/web/constants.js``
# mirrors this exact set.
SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    # thumb: wrist -> CMC -> MCP -> IP -> TIP
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    # index: wrist -> MCP -> PIP -> DIP -> TIP
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    # middle: wrist -> MCP -> PIP -> DIP -> TIP
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    # ring: wrist -> MCP -> PIP -> DIP -> TIP
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    # pinky: wrist -> MCP -> PIP -> DIP -> TIP
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)

# --------------------------------------------------------------------------------------------- #
# Gesture-classification label space (HaGRID v1 — the single source of truth, index == class id) #
# --------------------------------------------------------------------------------------------- #
# The 19 HaGRID v1 gesture classes in their canonical order. The list index IS the integer class
# id used by the classifier head and the ONNX ``gesture_logits`` output, so this ordering is the
# one definition shared by training, export, and the live worker — never re-typed elsewhere.
GESTURE_CLASSES: tuple[str, ...] = (
    "call",
    "dislike",
    "fist",
    "four",
    "like",
    "mute",
    "ok",
    "one",
    "palm",
    "peace",
    "peace_inverted",
    "rock",
    "stop",
    "stop_inverted",
    "three",
    "three2",
    "two_up",
    "two_up_inverted",
    "no_gesture",
)

NUM_GESTURE_CLASSES: int = len(GESTURE_CLASSES)

# --------------------------------------------------------------------------------------------- #
# Dynamic (temporal) gesture label space (the single source of truth, index == class id)        #
# --------------------------------------------------------------------------------------------- #
# The dynamic motion-gesture classes in their canonical order. The list index IS the integer
# class id emitted by the temporal keypoint-sequence model's ``dynamic_gesture_logits`` output and
# is the same ordering used by the deterministic rule detector — never re-typed elsewhere. Index 0
# ("idle") is the negative / no-motion class (no dynamic gesture is occurring).
DYNAMIC_GESTURE_CLASSES: tuple[str, ...] = (
    "idle",
    "zoom_in",
    "zoom_out",
    "click",
    "swipe_left",
    "swipe_right",
    "swipe_up",
    "swipe_down",
)

NUM_DYNAMIC_GESTURE_CLASSES: int = len(DYNAMIC_GESTURE_CLASSES)

# --------------------------------------------------------------------------------------------- #
# Rule-based Apple-Vision-Pro interaction label space (SEPARATE from DYNAMIC_GESTURE_CLASSES)    #
# --------------------------------------------------------------------------------------------- #
# The deterministic visionOS-style interaction labels resolved by the rule-based detector. The
# single-hand labels ("none", "tap", "double_tap", "hold", "drag") populate the per-hand
# ``interaction`` field of a :class:`KeypointMessage`; the two-hand labels ("two_hand_zoom_in",
# "two_hand_zoom_out", "two_hand_rotate_cw", "two_hand_rotate_ccw", "two_hand_pan") populate the
# fused ``two_hand_interaction`` field. This is its own label space and is deliberately NOT the
# same as :data:`DYNAMIC_GESTURE_CLASSES`.
INTERACTION_CLASSES: tuple[str, ...] = (
    "none",
    "tap",
    "double_tap",
    "hold",
    "drag",
    "two_hand_zoom_in",
    "two_hand_zoom_out",
    "two_hand_rotate_cw",
    "two_hand_rotate_ccw",
    "two_hand_pan",
)

NUM_INTERACTION_CLASSES: int = len(INTERACTION_CLASSES)

# --------------------------------------------------------------------------------------------- #
# Learned two-hand interaction label space (the [B,T,84] two-hand temporal model)               #
# --------------------------------------------------------------------------------------------- #
# Label space for the LEARNED two-hand gesture model (trained on HOT3D two-hand keypoint clips).
# It is the two-hand subset of :data:`INTERACTION_CLASSES` with a leading "none" — index 0 is the
# negative / no-two-hand-motion class. The list index IS the integer class id emitted by the
# two-hand model's ``two_hand_interaction_logits`` output. Kept separate from
# :data:`DYNAMIC_GESTURE_CLASSES` (single-hand) and aligned by NAME with the two-hand verbs the
# rule-based detector emits, so the learned model and the geometric baseline share one vocabulary.
TWO_HAND_INTERACTION_CLASSES: tuple[str, ...] = (
    "none",
    "two_hand_zoom_in",
    "two_hand_zoom_out",
    "two_hand_rotate_cw",
    "two_hand_rotate_ccw",
    "two_hand_pan",
)

NUM_TWO_HAND_INTERACTION_CLASSES: int = len(TWO_HAND_INTERACTION_CLASSES)

# Two-hand keypoint-clip feature dim: BOTH hands' 21 keypoints x 2 coords == 84. A frame is
# ``[left(21*2) || right(21*2)]`` flattened ``[x0,y0,...]`` in full-frame coords / frame diagonal;
# a hand absent in a frame contributes its 42 zeros.
TWO_HAND_FEATURE_DIM: int = 2 * NUM_KEYPOINTS * 2  # 2 hands * 21 keypoints * 2 (x, y) coords


# --------------------------------------------------------------------------------------------- #
# Crop convention (shared by the dataset loader AND the live localizer — numpy only)            #
# --------------------------------------------------------------------------------------------- #
CROP_SIZE: int = 128  # square hand-crop side length S (S x S), in pixels
CROP_PAD_RATIO: float = 0.3  # fraction of the longer bbox side added as padding on every side


def square_and_pad(
    bbox_xyxy: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """Turn a right-hand bbox into a padded square crop box clamped to image bounds.

    Both the HOT3D dataset loader (training, GT-projected bbox) and the live MediaPipe localizer
    (inference, detected bbox) call this so train and inference share one input distribution.

    Args:
        bbox_xyxy: ``(x_min, y_min, x_max, y_max)`` in pixel coordinates.
        image_width: source image width in pixels.
        image_height: source image height in pixels.

    Returns:
        ``(left, top, right, bottom)`` integer pixel crop box. The box is made square and padded
        by ``CROP_PAD_RATIO`` before clamping; clamping against the image border may shave one
        side, so the returned box is square *before* clamp and only deviates near borders. The
        actual resize of the cropped pixels to ``CROP_SIZE x CROP_SIZE`` happens caller-side
        (cv2 in the loader / localizer) — this function stays numpy-only and image-free.
    """
    x_min, y_min, x_max, y_max = bbox_xyxy
    box = np.asarray([x_min, y_min, x_max, y_max], dtype=np.float64)

    center_x = (box[0] + box[2]) / 2.0
    center_y = (box[1] + box[3]) / 2.0
    box_width = box[2] - box[0]
    box_height = box[3] - box[1]

    longer_side = float(max(box_width, box_height))
    half_side = longer_side * (1.0 + 2.0 * CROP_PAD_RATIO) / 2.0

    left = center_x - half_side
    top = center_y - half_side
    right = center_x + half_side
    bottom = center_y + half_side

    clamped_left = round(max(0.0, left))
    clamped_top = round(max(0.0, top))
    clamped_right = round(min(float(image_width), right))
    clamped_bottom = round(min(float(image_height), bottom))

    return clamped_left, clamped_top, clamped_right, clamped_bottom


# --------------------------------------------------------------------------------------------- #
# WebSocket payload contract                                                                     #
# --------------------------------------------------------------------------------------------- #
class _KeypointMessageRequired(TypedDict):
    """The four always-present keys of a :class:`KeypointMessage` (see that class for semantics)."""

    keypoints: list[float]
    handedness: str
    confidence: float
    ts: float


class KeypointMessage(_KeypointMessageRequired, total=False):
    """JSON payload pushed to the browser over the WebSocket.

    ``keypoints`` is a flat list of length ``NUM_KEYPOINTS * coord_dim`` (row-major: keypoint 0's
    coords, then keypoint 1's, ...). The coord dimension (2 or 3) is a runtime/model property, so
    it is not pinned as a constant here; the browser infers it from ``len(keypoints) // 21``.

    ``keypoints``/``handedness``/``confidence``/``ts`` are REQUIRED (inherited from
    :class:`_KeypointMessageRequired`). ``gesture`` (a name from :data:`GESTURE_CLASSES`) and its
    ``gesture_confidence`` are OPTIONAL: they appear only when (static) gesture classification ran,
    so the pose-only default payload stays exactly the four required keys.

    ``dynamic_gesture`` (a name from :data:`DYNAMIC_GESTURE_CLASSES`) and its
    ``dynamic_gesture_confidence`` are likewise OPTIONAL, appearing only when the temporal dynamic-
    gesture model ran. ``interaction`` / ``interaction_value`` are OPTIONAL fields carrying a
    resolved interaction name and its scalar value (e.g. a pinch amount or zoom factor); they appear
    only when an interaction was derived. Every optional field is independent: omitting all of them
    yields the byte-identical four-key pose-only payload.

    The OPTIONAL frame-placement fields let the browser place each hand at its real position in the
    full capture frame instead of inside its isolated crop: ``crop_left`` / ``crop_top`` /
    ``crop_right`` / ``crop_bottom`` are the hand's crop box in FULL-FRAME pixel coordinates, and
    ``frame_width`` / ``frame_height`` are the capture frame size in pixels. The OPTIONAL
    ``two_hand_interaction`` (a name from :data:`INTERACTION_CLASSES`) and its scalar
    ``two_hand_value`` carry the fused two-hand Apple-Vision-Pro interaction (e.g. zoom / rotate /
    pan derived from both hands). Like every other optional field these appear only when supplied.
    """

    gesture: str
    gesture_confidence: float
    dynamic_gesture: str
    dynamic_gesture_confidence: float
    interaction: str
    interaction_value: float
    crop_left: int
    crop_top: int
    crop_right: int
    crop_bottom: int
    frame_width: int
    frame_height: int
    two_hand_interaction: str
    two_hand_value: float


def build_keypoint_message(
    keypoints: list[float],
    handedness: str,
    confidence: float,
    ts: float,
    gesture: str | None = None,
    gesture_confidence: float | None = None,
    dynamic_gesture: str | None = None,
    dynamic_gesture_confidence: float | None = None,
    interaction: str | None = None,
    interaction_value: float | None = None,
    crop_box: tuple[int, int, int, int] | None = None,
    frame_width: int | None = None,
    frame_height: int | None = None,
    two_hand_interaction: str | None = None,
    two_hand_value: float | None = None,
) -> KeypointMessage:
    """Construct a :class:`KeypointMessage` from already-flattened keypoints.

    The four base keys are always present. Each optional field (``gesture`` /
    ``gesture_confidence``, ``dynamic_gesture`` / ``dynamic_gesture_confidence``, ``interaction`` /
    ``interaction_value``) is added ONLY when its corresponding argument is not None, so the
    pose-only payload (all optional args None) is byte-identical to the original four-key message.

    The frame-placement and two-hand args are likewise additive: when ``crop_box`` is not None its
    ``(left, top, right, bottom)`` tuple is unpacked into the ``crop_left`` / ``crop_top`` /
    ``crop_right`` / ``crop_bottom`` keys; ``frame_width`` / ``frame_height`` /
    ``two_hand_interaction`` / ``two_hand_value`` each add their key only when not None.
    """
    message: KeypointMessage = {
        "keypoints": keypoints,
        "handedness": handedness,
        "confidence": confidence,
        "ts": ts,
    }
    if gesture is not None:
        message["gesture"] = gesture
    if gesture_confidence is not None:
        message["gesture_confidence"] = gesture_confidence
    if dynamic_gesture is not None:
        message["dynamic_gesture"] = dynamic_gesture
    if dynamic_gesture_confidence is not None:
        message["dynamic_gesture_confidence"] = dynamic_gesture_confidence
    if interaction is not None:
        message["interaction"] = interaction
    if interaction_value is not None:
        message["interaction_value"] = interaction_value
    if crop_box is not None:
        crop_left, crop_top, crop_right, crop_bottom = crop_box
        message["crop_left"] = crop_left
        message["crop_top"] = crop_top
        message["crop_right"] = crop_right
        message["crop_bottom"] = crop_bottom
    if frame_width is not None:
        message["frame_width"] = frame_width
    if frame_height is not None:
        message["frame_height"] = frame_height
    if two_hand_interaction is not None:
        message["two_hand_interaction"] = two_hand_interaction
    if two_hand_value is not None:
        message["two_hand_value"] = two_hand_value
    return message


# --------------------------------------------------------------------------------------------- #
# ONNX I/O contract                                                                             #
# --------------------------------------------------------------------------------------------- #
# Exported graphs must match what the ORT pose worker expects.
#   * CNN input  name: ``ONNX_INPUT_NAME_CNN``      ("hand_crop"), shape [batch, C, S, S]
#   * temporal   input name: ``ONNX_INPUT_NAME_TEMPORAL`` ("hand_clip"), shape [batch, seq, C, S, S]
#   * output     name: ``ONNX_OUTPUT_NAME`` ("keypoints")
# Output shape is [batch, 21, D] for the CNN and [batch, seq, 21, D] for the temporal models;
# coordinates are crop-relative, normalized to [0, 1] (x, y over CROP_SIZE; z in normalized
# metric units for D == 3). Dynamic axes are named "batch" (all models) and "seq" (temporal).
ONNX_OPSET: int = 17
ONNX_INPUT_NAME_CNN: str = "hand_crop"
ONNX_INPUT_NAME_TEMPORAL: str = "hand_clip"
ONNX_OUTPUT_NAME: str = "keypoints"
ONNX_DYNAMIC_AXIS_BATCH: str = "batch"
ONNX_DYNAMIC_AXIS_SEQ: str = "seq"

# Gesture classifier graph I/O. It reuses the CNN input name ("hand_crop") because the gesture
# model consumes the identical [batch, C, S, S] hand crop with identical preprocessing; its output
# is ``gesture_logits`` of shape [batch, NUM_GESTURE_CLASSES].
ONNX_INPUT_NAME_GESTURE: str = "hand_crop"
ONNX_OUTPUT_NAME_GESTURE: str = "gesture_logits"

# Dynamic (temporal) gesture graph I/O. This model consumes a clip of flattened 2-D keypoints
# ("keypoint_clip") of shape [batch, seq, 2 * NUM_KEYPOINTS] == [B, T, 42] and emits
# ``dynamic_gesture_logits`` of shape [batch, NUM_DYNAMIC_GESTURE_CLASSES]. Dynamic axes reuse the
# "batch" and "seq" names declared above.
ONNX_INPUT_NAME_DYNAMIC: str = "keypoint_clip"
ONNX_OUTPUT_NAME_DYNAMIC: str = "dynamic_gesture_logits"

# Learned two-hand gesture graph I/O. Consumes a clip of BOTH hands' flattened 2-D keypoints
# ("two_hand_keypoint_clip") of shape [batch, seq, TWO_HAND_FEATURE_DIM] == [B, T, 84] and emits
# ``two_hand_interaction_logits`` of shape [batch, NUM_TWO_HAND_INTERACTION_CLASSES]. Dynamic axes
# reuse the "batch" and "seq" names declared above.
ONNX_INPUT_NAME_TWO_HAND: str = "two_hand_keypoint_clip"
ONNX_OUTPUT_NAME_TWO_HAND: str = "two_hand_interaction_logits"


# --------------------------------------------------------------------------------------------- #
# Control protocol (orchestrator REQ/REP on CONTROL_ENDPOINT)                                    #
# --------------------------------------------------------------------------------------------- #
class ControlCommand(str, Enum):
    """Control-plane message verbs exchanged over :data:`CONTROL_ENDPOINT`.

    ``str`` base (not ``StrEnum``, which is 3.11+) so members JSON-serialize as plain strings.
    """

    START = "START"
    STOP = "STOP"
    STATUS = "STATUS"
    HEARTBEAT = "HEARTBEAT"


# JSON message keys for control-plane envelopes (named to avoid magic strings).
CONTROL_KEY_COMMAND: str = "command"
CONTROL_KEY_STAGE: str = "stage"
CONTROL_KEY_PAYLOAD: str = "payload"


def encode_control_message(
    command: ControlCommand,
    stage: str = "",
    payload: dict[str, object] | None = None,
) -> bytes:
    """Encode a control message as UTF-8 JSON bytes ready to send on the control socket."""
    envelope: dict[str, object] = {
        CONTROL_KEY_COMMAND: command.value,
        CONTROL_KEY_STAGE: stage,
        CONTROL_KEY_PAYLOAD: payload if payload is not None else {},
    }
    return json.dumps(envelope).encode("utf-8")


def decode_control_message(
    raw: bytes,
) -> tuple[ControlCommand, str, dict[str, object]]:
    """Decode control-socket bytes into ``(command, stage, payload)``.

    Raises:
        ValueError: if the bytes are not valid JSON or carry an unknown command verb.
    """
    try:
        envelope = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed control message: {raw!r}") from exc

    command_raw = envelope.get(CONTROL_KEY_COMMAND)
    try:
        command = ControlCommand(command_raw)
    except ValueError as exc:
        raise ValueError(f"unknown control command: {command_raw!r}") from exc

    stage = str(envelope.get(CONTROL_KEY_STAGE, ""))
    payload_obj = envelope.get(CONTROL_KEY_PAYLOAD, {})
    payload: dict[str, object] = payload_obj if isinstance(payload_obj, dict) else {}
    return command, stage, payload
