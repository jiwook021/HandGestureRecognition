"""Offline video hand-pose (and optional gesture) demo — no webcam, no ZeroMQ.

Reads a video file frame by frame, locates a hand with the MediaPipe HandLandmarker, runs the
trained ONNX pose model (and optionally a gesture classifier) on the crop, and writes an annotated
``mp4`` where the predicted skeleton is drawn back onto the FULL frame inside the hand's crop box.
Frames without a detected hand are written through unchanged.

Reuses the same pure helpers as the live ``infer_server`` and the image demo
(:func:`~src.localize.hand_localizer.locate_hand`,
:func:`~src.inference.infer_server.preprocess_crop` / ``postprocess_keypoints``) and the image
demo's drawing / session helpers so the offline and live input distributions match. ``onnxruntime``
/ ``mediapipe`` are imported lazily so this module imports without them.
"""

from __future__ import annotations

import argparse
import logging
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from src.contracts import (
    DYNAMIC_GESTURE_CLASSES,
    ONNX_INPUT_NAME_DYNAMIC,
    ONNX_OUTPUT_NAME_DYNAMIC,
)
from src.demo_image import (
    ARCH_CHOICES,
    DEFAULT_ARCH,
    DEFAULT_COORD_DIM,
    DEFAULT_HANDS,
    DEFAULT_LANDMARKER,
    DEFAULT_POSE_ONNX,
    DEFAULT_POSE_PROVIDER,
    DEVICE_AUTO,
    DEVICE_CHOICES,
    LABEL_ORIGIN,
    POSE_PROVIDER_CHOICES,
    _softmax,
    build_live_pose_provider,
    build_session,
    draw_label_at,
    draw_skeleton_in_box,
    resolve_recognizer_onnx,
    run_gesture,
    run_pose_mirrored,
    run_provider_pose_mirrored,
)
from src.inference.infer_server import (
    DEFAULT_DYNAMIC_SEQ_LEN,
    DYNAMIC_KEYPOINT_DIM,
)
from src.inference.pose_providers import PROVIDER_CNN
from src.interaction.pinch_detector import PinchInteractionDetector
from src.localize.hand_localizer import (
    HANDS_CHOICES,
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
DEFAULT_OUTPUT: str = "demo_out.mp4"
DEFAULT_EVERY: int = 1  # process every Nth frame (others written unchanged)
OUTPUT_FOURCC: str = "mp4v"
FALLBACK_FPS: float = 30.0  # used when the container reports an unusable frame rate

# Dynamic-recognizer / interaction labels are stacked under the per-hand gesture label.
DYNAMIC_LABEL_DY_PX: int = 16  # vertical offset for the dynamic-gesture label line
INTERACTION_LABEL_DY_PX: int = 32  # vertical offset for the interaction label line


class VideoAnnotator:
    """Stateful per-frame annotator for the offline video demo (multi-hand, mirror-aware).

    Holds the keypoint source — either the ``cnn`` ONNX pose session OR a live
    ``mediapipe`` pose provider (exactly one) — and the resolved recognizer (STATIC ``cnn`` gesture
    session, or a DYNAMIC
    ``gru`` / ``transformer`` keypoint-sequence session) plus, for the dynamic / interaction paths,
    one sliding keypoint window and one :class:`PinchInteractionDetector` **per hand** (keyed by
    handedness) so each hand keeps an independent trajectory. Each detected hand is run through the
    mirror-aware pose path, its skeleton drawn back onto the full frame inside its crop box, and its
    gesture / dynamic-gesture / interaction labels stacked near the crop box.
    """

    def __init__(
        self,
        *,
        pose_session: ort.InferenceSession | None,
        coord_dim: int,
        hands: str,
        static_session: ort.InferenceSession | None,
        dynamic_session: ort.InferenceSession | None,
        dynamic_seq_len: int,
        enable_interaction: bool,
        pose_provider: LivePoseProvider | None = None,
    ) -> None:
        if (pose_session is None) == (pose_provider is None):
            raise ValueError(
                "exactly one of pose_session (cnn) or pose_provider (mediapipe) is required"
            )
        self._pose_session = pose_session
        self._pose_provider = pose_provider
        self._coord_dim = coord_dim
        self._hands = hands
        self._static_session = static_session
        self._dynamic_session = dynamic_session
        self._dynamic_seq_len = dynamic_seq_len
        self._enable_interaction = enable_interaction
        self._dynamic_windows: dict[str, deque[npt.NDArray[np.float32]]] = {}
        self._detectors: dict[str, PinchInteractionDetector] = {}

    def annotate(self, frame_bgr: npt.NDArray[np.uint8], landmarker: object) -> bool:
        """Detect + annotate every selected hand in ``frame_bgr`` in place. ``True`` if any."""
        located = locate_hands(frame_bgr, landmarker, hands=self._hands)
        if not located:
            return False
        for crop_bgr, handedness, _confidence, crop_box, _landmarks in located:
            if self._pose_session is not None:
                keypoints_xy = run_pose_mirrored(
                    self._pose_session, crop_bgr, self._coord_dim, handedness
                )
            else:
                assert self._pose_provider is not None
                keypoints_xy = run_provider_pose_mirrored(
                    self._pose_provider, crop_bgr, handedness
                )
            draw_skeleton_in_box(frame_bgr, keypoints_xy, crop_box)
            self._draw_hand_labels(frame_bgr, crop_bgr, keypoints_xy, handedness, crop_box)
        return True

    def _draw_hand_labels(
        self,
        frame_bgr: npt.NDArray[np.uint8],
        crop_bgr: npt.NDArray[np.uint8],
        keypoints_xy: npt.NDArray[np.float32],
        handedness: str,
        crop_box: tuple[int, int, int, int],
    ) -> None:
        """Draw this hand's static/dynamic gesture + interaction labels near ``crop_box``."""
        base_x = crop_box[0] + LABEL_ORIGIN[0]
        base_y = crop_box[1] + LABEL_ORIGIN[1]
        if self._static_session is not None:
            name, conf = run_gesture(self._static_session, crop_bgr)
            draw_label_at(frame_bgr, f"{name} {conf:.2f}", (base_x, base_y))
        dynamic = self._run_dynamic(keypoints_xy, handedness)
        if dynamic is not None:
            name, conf = dynamic
            draw_label_at(frame_bgr, f"{name} {conf:.2f}", (base_x, base_y + DYNAMIC_LABEL_DY_PX))
        interaction = self._run_interaction(keypoints_xy, handedness)
        if interaction is not None:
            name, value = interaction
            draw_label_at(
                frame_bgr, f"{name} {value:.2f}", (base_x, base_y + INTERACTION_LABEL_DY_PX)
            )

    def _run_dynamic(
        self, keypoints_xy: npt.NDArray[np.float32], handedness: str
    ) -> tuple[str, float] | None:
        """Push this hand's keypoints into its window; classify once the window is full."""
        if self._dynamic_session is None:
            return None
        window = self._dynamic_windows.setdefault(
            handedness, deque(maxlen=self._dynamic_seq_len)
        )
        flat = np.asarray(keypoints_xy[:, :DYNAMIC_KEYPOINT_DIM], dtype=np.float32).reshape(-1)
        window.append(flat)
        if len(window) < self._dynamic_seq_len:
            return None
        clip = np.stack(list(window), axis=0)[np.newaxis, ...]  # [1, T, 2 * K]
        outputs = self._dynamic_session.run(
            [ONNX_OUTPUT_NAME_DYNAMIC], {ONNX_INPUT_NAME_DYNAMIC: clip}
        )
        logits = np.squeeze(np.asarray(outputs[0], dtype=np.float32))
        probabilities = _softmax(logits)
        best_index = int(np.argmax(probabilities))
        return DYNAMIC_GESTURE_CLASSES[best_index], float(probabilities[best_index])

    def _run_interaction(
        self, keypoints_xy: npt.NDArray[np.float32], handedness: str
    ) -> tuple[str, float] | None:
        """Feed this hand's per-frame keypoints to its pinch/zoom/swipe detector."""
        if not self._enable_interaction:
            return None
        detector = self._detectors.setdefault(handedness, PinchInteractionDetector())
        detector.add_frame(np.asarray(keypoints_xy[:, :DYNAMIC_KEYPOINT_DIM], dtype=np.float64))
        return detector.detect()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the video demo."""
    parser = argparse.ArgumentParser(description="Offline video hand-pose / gesture demo.")
    parser.add_argument("--video", required=True, help="path to the input video")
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
        help="recognizer arch: cnn (static gesture), gru/transformer (dynamic keypoint-sequence)",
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
        "--dynamic-onnx", default=None, help="explicit dynamic recognizer .onnx path"
    )
    parser.add_argument(
        "--dynamic-seq-len",
        type=int,
        default=DEFAULT_DYNAMIC_SEQ_LEN,
        help="keypoint-clip length fed to the dynamic recognizer and the interaction detector",
    )
    parser.add_argument(
        "--no-interaction",
        action="store_true",
        help="disable the rule-based pinch/zoom/swipe interaction detector (on by default)",
    )
    parser.add_argument(
        "--coord-dim", type=int, default=DEFAULT_COORD_DIM, help="keypoint coord dim (2 or 3)"
    )
    parser.add_argument(
        "--landmarker", default=DEFAULT_LANDMARKER, help="MediaPipe HandLandmarker .task path"
    )
    parser.add_argument("--out", default=DEFAULT_OUTPUT, help="annotated output video path")
    parser.add_argument(
        "--every", type=int, default=DEFAULT_EVERY, help="run detection every Nth frame"
    )
    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default=DEVICE_AUTO,
        help="ONNX provider: auto (CPU, safe default), cpu, or cuda (CUDA->CPU fallback)",
    )
    return parser.parse_args(argv)


def _open_writer(
    capture: cv2.VideoCapture, output_path: str
) -> tuple[cv2.VideoWriter, int]:
    """Open an mp4 writer matching the capture frame size / rate. Returns (writer, frame count)."""
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0.0:
        fps = FALLBACK_FPS
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*OUTPUT_FOURCC)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    return writer, frame_count


def build_recognizer_sessions(
    arch: str, gesture_onnx: str | None, dynamic_onnx: str | None, device: str
) -> tuple[ort.InferenceSession | None, ort.InferenceSession | None]:
    """Resolve + load the recognizer for ``--arch`` as ``(static_session, dynamic_session)``.

    ``cnn`` resolves to the STATIC gesture session; ``gru`` / ``transformer`` to the DYNAMIC
    keypoint-sequence session. An explicit ``--gesture-onnx`` / ``--dynamic-onnx`` wins over the
    per-arch default. A missing recognizer file is skipped with a warning so pose still runs. At
    most one of the two returned sessions is non-``None``.
    """
    recognizer = resolve_recognizer_onnx(arch, gesture_onnx, dynamic_onnx)
    if recognizer is None:
        return None, None
    kind, path = recognizer
    if not Path(path).is_file():
        logger.warning("recognizer onnx %s missing for arch %s; showing pose only", path, arch)
        return None, None
    session = build_session(path, device)
    if kind == "static":
        return session, None
    return None, session


def main(argv: list[str] | None = None) -> int:
    """Run the offline video demo end-to-end. Returns a process exit code."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    if args.every < 1:
        logger.error("--every must be >= 1; got %d", args.every)
        return 1

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        logger.error("could not open video: %s", args.video)
        return 1

    landmarker = build_image_landmarker(args.landmarker)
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
            capture.release()
            return 1
    static_session, dynamic_session = build_recognizer_sessions(
        args.arch, args.gesture_onnx, args.dynamic_onnx, args.device
    )
    annotator = VideoAnnotator(
        pose_session=pose_session,
        coord_dim=args.coord_dim,
        hands=args.hands,
        static_session=static_session,
        dynamic_session=dynamic_session,
        dynamic_seq_len=args.dynamic_seq_len,
        enable_interaction=not args.no_interaction,
        pose_provider=pose_provider,
    )

    writer, frame_count = _open_writer(capture, args.out)
    if not writer.isOpened():
        logger.error("could not open video writer: %s", args.out)
        capture.release()
        return 1
    logger.info("processing %s (~%d frames) -> %s", args.video, frame_count, args.out)

    frame_index = 0
    hands_drawn = 0
    try:
        while True:
            read_ok, frame_bgr = capture.read()
            if not read_ok:
                break
            if frame_index % args.every == 0 and annotator.annotate(frame_bgr, landmarker):
                hands_drawn += 1
            writer.write(frame_bgr)
            frame_index += 1
    except ImportError as exc:  # provider's heavy deps fire lazily on first predict_crop
        logger.error("pose provider %r failed (missing dependency): %s", args.pose_provider, exc)
        return 1
    finally:
        capture.release()
        writer.release()

    logger.info("wrote %s (%d frames, %d annotated)", args.out, frame_index, hands_drawn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
