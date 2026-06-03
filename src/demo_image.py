"""Offline single-image hand-pose (and optional gesture) demo — no webcam, no ZeroMQ.

Loads one still image, runs the MediaPipe HandLandmarker to crop the selected hand(s) (``--hands``
right/left/both), feeds each crop through the trained ONNX pose model (mirroring left hands the way
the live worker does), and draws each predicted 21-keypoint skeleton back onto the full frame. With
``--arch cnn`` (or an explicit ``--gesture-onnx``) it also classifies the static gesture per hand
and overlays the label; ``--arch gru|transformer`` needs a frame sequence, so on a single image it
is reported as pose-only. The annotated full frame is written to ``--out``.

This is the offline analog of the live ``infer_server`` data plane: it reuses the exact same pure
helpers (:func:`~src.localize.hand_localizer.locate_hands`,
:func:`~src.inference.infer_server.preprocess_crop`,
:func:`~src.inference.infer_server.postprocess_keypoints`) so the offline and live input
distributions match. ``onnxruntime`` / ``mediapipe`` are imported lazily so this module imports
without them.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from src.contracts import (
    GESTURE_CLASSES,
    NUM_KEYPOINTS,
    ONNX_INPUT_NAME_CNN,
    ONNX_INPUT_NAME_GESTURE,
    ONNX_OUTPUT_NAME,
    ONNX_OUTPUT_NAME_GESTURE,
    SKELETON_EDGES,
)
from src.inference.infer_server import postprocess_keypoints, preprocess_crop
from src.inference.pose_providers import (
    LIVE_PROVIDER_NAMES,
    PROVIDER_CNN,
    build_pose_provider,
)
from src.localize.hand_localizer import (
    HANDS_CHOICES,
    LEFT_HAND_LABEL,
    build_image_landmarker,
    locate_hands,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy.typing as npt
    import onnxruntime as ort

    from src.inference.pose_providers import LivePoseProvider

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers)                                                            #
# --------------------------------------------------------------------------------------------- #
DEFAULT_POSE_ONNX: str = "checkpoints/cnn/model.onnx"
DEFAULT_LANDMARKER: str = "models/hand_landmarker.task"
DEFAULT_OUTPUT: str = "demo_out.png"
DEFAULT_COORD_DIM: int = 2
COORD_DIM_2D: int = 2  # the (x, y) pair count we plot
DEFAULT_HANDS: str = "both"

# Recognizer architecture selection (mirrors the supervisor's --arch mapping). ``cnn`` is the STATIC
# per-frame gesture classifier; ``gru`` / ``transformer`` are DYNAMIC temporal keypoint-sequence
# recognizers (which need a frame window -> video only). Explicit --gesture-onnx / --dynamic-onnx
# override the per-arch default; a missing recognizer file is skipped (pose still runs).
ARCH_CNN: str = "cnn"
ARCH_GRU: str = "gru"
ARCH_TRANSFORMER: str = "transformer"
ARCH_CHOICES: tuple[str, ...] = (ARCH_CNN, ARCH_GRU, ARCH_TRANSFORMER)
DEFAULT_ARCH: str = ARCH_CNN
DEFAULT_POSE_PROVIDER: str = PROVIDER_CNN
POSE_PROVIDER_CHOICES: tuple[str, ...] = LIVE_PROVIDER_NAMES
PROVIDER_SEQ_LEN: int = 1  # single-frame demos: the provider window is one frame
DEFAULT_STATIC_GESTURE_ONNX: str = "checkpoints/gesture_cnn/model.onnx"
DEFAULT_DYNAMIC_ONNX_BY_ARCH: dict[str, str] = {
    ARCH_GRU: "checkpoints/dynamic_gru/model.onnx",
    ARCH_TRANSFORMER: "checkpoints/dynamic_transformer/model.onnx",
}

# Mirror-at-inference: the pose model is trained on right hands only, so a left hand is run by
# horizontally flipping its crop, then un-mirroring the predicted x of every keypoint (x -> 1 - x).
MIRROR_ORIGIN: float = 1.0  # normalized [0, 1] image coordinate space

CUDA_PROVIDER: str = "CUDAExecutionProvider"
CPU_PROVIDER: str = "CPUExecutionProvider"

DEVICE_AUTO: str = "auto"
DEVICE_CPU: str = "cpu"
DEVICE_CUDA: str = "cuda"
DEVICE_CHOICES: tuple[str, ...] = (DEVICE_AUTO, DEVICE_CPU, DEVICE_CUDA)

# Overlay styling (BGR).
SKELETON_COLOR_BGR: tuple[int, int, int] = (200, 200, 200)
KEYPOINT_COLOR_BGR: tuple[int, int, int] = (0, 0, 255)
LABEL_COLOR_BGR: tuple[int, int, int] = (0, 255, 0)
SKELETON_THICKNESS_PX: int = 1
KEYPOINT_RADIUS_PX: int = 2
LABEL_ORIGIN: tuple[int, int] = (5, 18)
LABEL_FONT_SCALE: float = 0.5
LABEL_THICKNESS_PX: int = 1


def _cuda_is_usable() -> bool:
    """Return ``True`` only when a real, in-process-usable CUDA device is available.

    Checks (defensively, behind a try/except so any failure means "use CPU"):
    the ONNX Runtime build exposes the CUDA EP, and PyTorch sees at least one CUDA device.
    """
    try:
        import onnxruntime as ort
        import torch

        return (
            CUDA_PROVIDER in ort.get_available_providers()
            and torch.cuda.is_available()
            and torch.cuda.device_count() > 0
        )
    except Exception:  # pragma: no cover - any probe failure → CPU
        return False


def _select_providers(device: str) -> list[str]:
    """Map a ``--device`` choice to an ONNX Runtime provider list.

    Args:
        device: one of ``"auto"``, ``"cpu"``, ``"cuda"``.

    Returns:
        ``["CPUExecutionProvider"]`` for both ``cpu`` and ``auto``. ``auto`` is deliberately
        CPU-only: running MediaPipe in-process can break ORT's CUDA EP (yielding a scary
        ``CUDA failure 100`` EP-Error dump even when a GPU is otherwise present), and CPU is
        plenty fast for these single-image / single-video demos (~2.5 ms/inference). CUDA is
        therefore used **only** when explicitly requested via ``--device cuda``, which returns
        ``["CUDAExecutionProvider", "CPUExecutionProvider"]`` so it still falls back to CPU if
        CUDA init fails. :func:`_cuda_is_usable` reports whether CUDA *would* be usable but does
        not gate ``auto`` (that is the spec's safe default).
    """
    if device == DEVICE_CUDA:
        return [CUDA_PROVIDER, CPU_PROVIDER]
    return [CPU_PROVIDER]


def build_session(onnx_path: str, device: str = DEVICE_AUTO) -> ort.InferenceSession:
    """Create an ONNX Runtime session with cleanly selected providers. Lazy ``onnxruntime`` import.

    Args:
        onnx_path: filesystem path to the ``.onnx`` model.
        device: one of ``"auto"``, ``"cpu"``, ``"cuda"`` (see :func:`_select_providers`).

    Returns:
        A ready :class:`onnxruntime.InferenceSession`.

    Raises:
        FileNotFoundError: if ``onnx_path`` does not exist.
    """
    import onnxruntime as ort

    if not Path(onnx_path).is_file():
        raise FileNotFoundError(f"ONNX model missing: {onnx_path}")
    providers = _select_providers(device)
    logger.info("loading ONNX model %s (providers: %s)", onnx_path, providers)
    return ort.InferenceSession(onnx_path, providers=providers)


def run_pose(
    session: ort.InferenceSession, crop_bgr: npt.NDArray[np.uint8], coord_dim: int
) -> npt.NDArray[np.float32]:
    """Run the pose session on one crop and return crop-relative ``[NUM_KEYPOINTS, 2]`` coords.

    Args:
        session: the pose ONNX session.
        crop_bgr: ``[CROP_SIZE, CROP_SIZE, 3]`` uint8 BGR crop.
        coord_dim: keypoint coordinate dimension (2 or 3); only (x, y) is plotted.

    Returns:
        ``[NUM_KEYPOINTS, 2]`` float32 array of crop-relative ``[0, 1]`` (x, y) coordinates.
    """
    crop_chw = preprocess_crop(crop_bgr)  # [C, S, S], RGB, [0, 1]
    outputs = session.run([ONNX_OUTPUT_NAME], {ONNX_INPUT_NAME_CNN: crop_chw[np.newaxis, ...]})
    flat = postprocess_keypoints(outputs[0], coord_dim)
    keypoints = np.asarray(flat, dtype=np.float32).reshape(NUM_KEYPOINTS, coord_dim)
    return keypoints[:, :COORD_DIM_2D]


def run_pose_mirrored(
    session: ort.InferenceSession,
    crop_bgr: npt.NDArray[np.uint8],
    coord_dim: int,
    handedness: str,
) -> npt.NDArray[np.float32]:
    """Run pose on a crop, mirroring a left hand the way the live worker does.

    The pose model is trained on right hands only, so a hand labelled ``"Left"`` is run by flipping
    its crop horizontally before inference and un-mirroring the predicted x (``x -> 1 - x``); y is
    left untouched. A right hand is run unchanged. Returns crop-relative ``[NUM_KEYPOINTS, 2]``
    ``(x, y)`` coordinates in the hand's true (un-flipped) model space.

    Args:
        session: the pose ONNX session.
        crop_bgr: ``[CROP_SIZE, CROP_SIZE, 3]`` uint8 BGR crop.
        coord_dim: keypoint coordinate dimension (2 or 3); only (x, y) is plotted.
        handedness: MediaPipe label (``"Right"`` / ``"Left"``); only ``"Left"`` triggers the mirror.

    Returns:
        ``[NUM_KEYPOINTS, 2]`` float32 crop-relative ``(x, y)`` coordinates, un-mirrored.
    """
    is_left = handedness == LEFT_HAND_LABEL
    oriented_crop = crop_bgr[:, ::-1, :] if is_left else crop_bgr  # mirror left -> right
    keypoints_xy = run_pose(session, np.ascontiguousarray(oriented_crop), coord_dim)
    if is_left:
        keypoints_xy = keypoints_xy.copy()
        keypoints_xy[:, 0] = MIRROR_ORIGIN - keypoints_xy[:, 0]  # un-mirror x
    return keypoints_xy


def build_live_pose_provider(
    provider_name: str, pose_onnx: str, coord_dim: int
) -> LivePoseProvider:
    """Build a live (``mediapipe``) pose provider for the demos. Lazy heavy import.

    The provider's heavy stack (``mediapipe``) is imported only on its
    first :meth:`~src.inference.pose_providers.LivePoseProvider.predict_crop`, so construction here
    is cheap. ``pose_onnx`` / ``coord_dim`` are accepted for a uniform descriptor but ignored by the
    non-cnn providers (they bring their own weights).

    Args:
        provider_name: ``"mediapipe"`` (``"cnn"`` uses the ONNX session instead).
        pose_onnx: CNN pose ONNX path (descriptor only; unused by mediapipe).
        coord_dim: keypoint coordinate dim descriptor (unused by mediapipe).

    Returns:
        A provider exposing ``predict_crop(crop_bgr) -> (keypoints_xy, keypoints_z_or_None)``.
    """
    return build_pose_provider(
        provider_name,
        onnx_path=pose_onnx,
        coord_dim=coord_dim,
        temporal=None,
        seq_len=PROVIDER_SEQ_LEN,
    )


def run_provider_pose_mirrored(
    provider: LivePoseProvider, crop_bgr: npt.NDArray[np.uint8], handedness: str
) -> npt.NDArray[np.float32]:
    """Run a live pose provider on a crop with the SAME left-mirror handling as the ONNX path.

    A hand labelled ``"Left"`` is run by flipping its crop horizontally before the provider sees it
    and un-mirroring the predicted x (``x -> 1 - x``); y is untouched, the depth channel (if any) is
    discarded — these demos only plot ``(x, y)``. Returns crop-relative ``[NUM_KEYPOINTS, 2]``
    ``(x, y)`` in the hand's true (un-flipped) space, matching :func:`run_pose_mirrored`.

    Args:
        provider: a live pose provider exposing ``predict_crop``.
        crop_bgr: ``[CROP_SIZE, CROP_SIZE, 3]`` uint8 BGR crop.
        handedness: MediaPipe label (``"Right"`` / ``"Left"``); only ``"Left"`` triggers the mirror.

    Returns:
        ``[NUM_KEYPOINTS, 2]`` float32 crop-relative ``(x, y)`` coordinates, un-mirrored.
    """
    is_left = handedness == LEFT_HAND_LABEL
    oriented_crop = crop_bgr[:, ::-1, :] if is_left else crop_bgr  # mirror left -> right
    keypoints_xy, _depth = provider.predict_crop(np.ascontiguousarray(oriented_crop))
    keypoints_xy = np.asarray(keypoints_xy, dtype=np.float32)[:, :COORD_DIM_2D]
    if is_left:
        keypoints_xy = keypoints_xy.copy()
        keypoints_xy[:, 0] = MIRROR_ORIGIN - keypoints_xy[:, 0]  # un-mirror x
    return keypoints_xy


def resolve_recognizer_onnx(
    arch: str, gesture_onnx: str | None, dynamic_onnx: str | None
) -> tuple[str, str] | None:
    """Resolve ``(kind, path)`` for the recognizer from ``--arch`` and explicit overrides (pure).

    ``kind`` is ``"static"`` (``cnn`` -> gesture_cnn) or ``"dynamic"`` (``gru`` / ``transformer``).
    An explicit ``--gesture-onnx`` / ``--dynamic-onnx`` wins over the per-arch default. No
    filesystem check is done here — callers gate on existence and skip gracefully when missing.

    Returns:
        ``("static" | "dynamic", onnx_path)``, or ``None`` when no recognizer is selected.
    """
    if gesture_onnx is not None:
        return "static", gesture_onnx
    if dynamic_onnx is not None:
        return "dynamic", dynamic_onnx
    if arch == ARCH_CNN:
        return "static", DEFAULT_STATIC_GESTURE_ONNX
    return "dynamic", DEFAULT_DYNAMIC_ONNX_BY_ARCH[arch]


def run_gesture(
    session: ort.InferenceSession, crop_bgr: npt.NDArray[np.uint8]
) -> tuple[str, float]:
    """Classify the HaGRID gesture for one crop via softmax over ``gesture_logits``.

    Args:
        session: the gesture ONNX session.
        crop_bgr: ``[CROP_SIZE, CROP_SIZE, 3]`` uint8 BGR crop.

    Returns:
        ``(gesture_name, confidence)`` — the argmax class from :data:`GESTURE_CLASSES` and its
        softmax probability.
    """
    crop_chw = preprocess_crop(crop_bgr)
    outputs = session.run(
        [ONNX_OUTPUT_NAME_GESTURE], {ONNX_INPUT_NAME_GESTURE: crop_chw[np.newaxis, ...]}
    )
    logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
    probabilities = _softmax(logits)
    best_index = int(np.argmax(probabilities))
    return GESTURE_CLASSES[best_index], float(probabilities[best_index])


def _softmax(logits: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Numerically stable softmax over a 1-D logit vector."""
    shifted = logits - np.max(logits)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials)


def draw_skeleton(
    crop_bgr: npt.NDArray[np.uint8], keypoints_xy: npt.NDArray[np.float32]
) -> npt.NDArray[np.uint8]:
    """Draw the predicted skeleton + keypoints onto a copy of ``crop_bgr``.

    Args:
        crop_bgr: ``[H, W, 3]`` uint8 BGR image to annotate.
        keypoints_xy: ``[NUM_KEYPOINTS, 2]`` crop-relative ``[0, 1]`` (x, y) coordinates.

    Returns:
        A new annotated ``[H, W, 3]`` uint8 BGR image.
    """
    canvas = np.ascontiguousarray(crop_bgr.copy(), dtype=np.uint8)
    height, width = canvas.shape[0], canvas.shape[1]
    pixels = (keypoints_xy * np.array([width, height], dtype=np.float32)).astype(np.int32)
    for parent, child in SKELETON_EDGES:
        cv2.line(
            canvas,
            tuple(pixels[parent]),
            tuple(pixels[child]),
            SKELETON_COLOR_BGR,
            SKELETON_THICKNESS_PX,
        )
    for keypoint_index in range(NUM_KEYPOINTS):
        cv2.circle(
            canvas, tuple(pixels[keypoint_index]), KEYPOINT_RADIUS_PX, KEYPOINT_COLOR_BGR, -1
        )
    return canvas


def draw_skeleton_in_box(
    frame_bgr: npt.NDArray[np.uint8],
    keypoints_xy: npt.NDArray[np.float32],
    crop_box: tuple[int, int, int, int],
) -> None:
    """Draw the predicted skeleton onto ``frame_bgr`` in-place, scaled into ``crop_box``.

    Args:
        frame_bgr: full-frame ``[H, W, 3]`` uint8 BGR image, annotated in place.
        keypoints_xy: ``[NUM_KEYPOINTS, 2]`` crop-relative ``[0, 1]`` (x, y) coordinates.
        crop_box: ``(left, top, right, bottom)`` source-frame pixel box the crop was taken from.
    """
    left, top, right, bottom = crop_box
    offset = np.array([left, top], dtype=np.float32)
    scale = np.array([right - left, bottom - top], dtype=np.float32)
    pixels = (keypoints_xy * scale + offset).astype(np.int32)
    cv2.rectangle(
        frame_bgr, (left, top), (right, bottom), SKELETON_COLOR_BGR, SKELETON_THICKNESS_PX
    )
    for parent, child in SKELETON_EDGES:
        cv2.line(
            frame_bgr,
            tuple(pixels[parent]),
            tuple(pixels[child]),
            SKELETON_COLOR_BGR,
            SKELETON_THICKNESS_PX,
        )
    for keypoint_index in range(NUM_KEYPOINTS):
        cv2.circle(
            frame_bgr, tuple(pixels[keypoint_index]), KEYPOINT_RADIUS_PX, KEYPOINT_COLOR_BGR, -1
        )


def draw_gesture_label(canvas: npt.NDArray[np.uint8], label: str) -> None:
    """Overlay a gesture label string in-place at the top-left of ``canvas``."""
    draw_label_at(canvas, label, LABEL_ORIGIN)


def draw_label_at(
    canvas: npt.NDArray[np.uint8], label: str, origin: tuple[int, int]
) -> None:
    """Overlay ``label`` in-place at ``origin`` (bottom-left of the text) on ``canvas``."""
    cv2.putText(
        canvas,
        label,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        LABEL_FONT_SCALE,
        LABEL_COLOR_BGR,
        LABEL_THICKNESS_PX,
        cv2.LINE_AA,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the image demo."""
    parser = argparse.ArgumentParser(description="Offline single-image hand-pose / gesture demo.")
    parser.add_argument("--image", required=True, help="path to the input image")
    parser.add_argument("--pose-onnx", default=DEFAULT_POSE_ONNX, help="pose model .onnx path")
    parser.add_argument(
        "--pose-provider",
        choices=POSE_PROVIDER_CHOICES,
        default=DEFAULT_POSE_PROVIDER,
        help=(
            "pose source: cnn (default, the --pose-onnx ONNX session) or mediapipe "
            "(mediapipe replaces the ONNX session for keypoints; deps imported lazily)"
        ),
    )
    parser.add_argument(
        "--arch",
        choices=ARCH_CHOICES,
        default=DEFAULT_ARCH,
        help="recognizer arch: cnn (static gesture), gru/transformer (dynamic; needs video)",
    )
    parser.add_argument(
        "--hands",
        choices=HANDS_CHOICES,
        default=DEFAULT_HANDS,
        help="which hand(s) to detect and annotate (right/left/both)",
    )
    parser.add_argument(
        "--gesture-onnx", default=None, help="explicit static gesture classifier .onnx path"
    )
    parser.add_argument(
        "--dynamic-onnx", default=None, help="explicit dynamic recognizer .onnx (video only)"
    )
    parser.add_argument(
        "--coord-dim", type=int, default=DEFAULT_COORD_DIM, help="keypoint coord dim (2 or 3)"
    )
    parser.add_argument(
        "--landmarker", default=DEFAULT_LANDMARKER, help="MediaPipe HandLandmarker .task path"
    )
    parser.add_argument("--out", default=DEFAULT_OUTPUT, help="annotated output image path")
    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default=DEVICE_AUTO,
        help="ONNX provider: auto (CPU, safe default), cpu, or cuda (CUDA->CPU fallback)",
    )
    return parser.parse_args(argv)


def load_static_gesture_session(
    arch: str, gesture_onnx: str | None, dynamic_onnx: str | None, device: str
) -> ort.InferenceSession | None:
    """Resolve + load the STATIC gesture session for a single image, or ``None`` if unavailable.

    A single still frame cannot fill a dynamic keypoint window, so ``gru`` / ``transformer`` (and an
    explicit ``--dynamic-onnx``) are reported as "needs video" and produce no recognizer here. Only
    the static ``cnn`` path loads, and only when its onnx file exists (otherwise skipped pose-only).
    """
    recognizer = resolve_recognizer_onnx(arch, gesture_onnx, dynamic_onnx)
    if recognizer is None:
        return None
    kind, path = recognizer
    if kind == "dynamic":
        logger.warning("dynamic recognizer (%s) needs a video sequence; image is pose-only", arch)
        return None
    if not Path(path).is_file():
        logger.warning("static gesture onnx %s missing; showing pose only", path)
        return None
    return build_session(path, device)


def main(argv: list[str] | None = None) -> int:
    """Run the offline image demo end-to-end. Returns a process exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)

    frame_bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        logger.error("could not read image: %s", args.image)
        return 1

    landmarker = build_image_landmarker(args.landmarker)
    located = locate_hands(frame_bgr, landmarker, hands=args.hands)
    if not located:
        logger.error("no hand detected in %s; nothing to annotate", args.image)
        return 1

    use_cnn = args.pose_provider == PROVIDER_CNN
    pose_session = build_session(args.pose_onnx, args.device) if use_cnn else None
    pose_provider = None
    if not use_cnn:
        try:
            pose_provider = build_live_pose_provider(
                args.pose_provider, args.pose_onnx, args.coord_dim
            )
        except ImportError as exc:  # provider deps not installed
            logger.error(
                "pose provider %r unavailable (missing dependency): %s", args.pose_provider, exc
            )
            return 1
    gesture_session = load_static_gesture_session(
        args.arch, args.gesture_onnx, args.dynamic_onnx, args.device
    )

    annotated = np.ascontiguousarray(frame_bgr.copy(), dtype=np.uint8)
    try:
        for crop_bgr, handedness, confidence, crop_box, _landmarks in located:
            logger.info("detected %s hand (confidence %.3f)", handedness, confidence)
            if pose_session is not None:
                keypoints_xy = run_pose_mirrored(
                    pose_session, crop_bgr, args.coord_dim, handedness
                )
            else:
                assert pose_provider is not None
                keypoints_xy = run_provider_pose_mirrored(pose_provider, crop_bgr, handedness)
            draw_skeleton_in_box(annotated, keypoints_xy, crop_box)
            if gesture_session is not None:
                gesture_name, gesture_conf = run_gesture(gesture_session, crop_bgr)
                logger.info("gesture: %s (%.3f)", gesture_name, gesture_conf)
                label_origin = (crop_box[0] + LABEL_ORIGIN[0], crop_box[1] + LABEL_ORIGIN[1])
                draw_label_at(annotated, f"{gesture_name} {gesture_conf:.2f}", label_origin)
    except ImportError as exc:  # provider's heavy deps fire lazily on first predict_crop
        logger.error("pose provider %r failed (missing dependency): %s", args.pose_provider, exc)
        return 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(args.out, annotated):
        logger.error("failed to write output image: %s", args.out)
        return 1
    logger.info("wrote annotated frame: %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
