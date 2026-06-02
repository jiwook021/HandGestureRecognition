"""Extract per-frame BOTH-hands FULL-FRAME keypoints + the two-hand label from HOT3D.

This streams every HOT3D RGB frame through the SAME reader the offline interaction labeler uses
(:func:`iter_hot3d_interaction_frames`) so each frame carries both hands' full-frame pixel
keypoints, then runs the rule-based labeler (:class:`Hot3dInteractionLabeler`) over the identical
frame stream so each frame also gets its fused ``two_hand_label``. One JSONL row is written per
frame; the result is the two-hand keypoint-clip training signal that the synthetic-only path could
not provide. The HOT3D reader is imported lazily inside the labeler module, so this CLI (and the
pure :func:`build_two_hand_row` helper) import without ``projectaria_tools`` present.

Frozen per-row schema (one JSON object per line)::

    {
        "sequence_id": str,
        "participant_id": str,
        "timestamp_ns": int,
        "frame_index": int,
        "frame_size": [W, H],
        "two_hand_label": str,                       # member of TWO_HAND_INTERACTION_CLASSES
        "keypoints_frame_left":  [[x, y] * 21] | null,  # full-frame PIXELS, null when absent
        "keypoints_frame_right": [[x, y] * 21] | null
    }
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from src.contracts import TWO_HAND_INTERACTION_CLASSES
from src.data.hot3d_dataset import ARIA_RGB_STREAM_ID, find_sequence_dirs
from src.data.hot3d_interaction_labels import (
    HAND_LEFT,
    HAND_RIGHT,
    MIN_VISIBLE_KEYPOINTS_DEFAULT,
    FrameInteractionLabels,
    Hot3dInteractionLabeler,
    InteractionFrame,
    InteractionLabelerConfig,
    iter_hot3d_interaction_frames,
)

logger = logging.getLogger(__name__)

DEFAULT_DATA_ROOT: str = "data/hot3d"
DEFAULT_OUT: str = "data/hot3d_two_hand_keypoints.jsonl"
PROGRESS_INTERVAL: int = 2000


def build_two_hand_row(
    interaction_frame: InteractionFrame,
    two_hand_label: str,
) -> dict[str, object]:
    """Build one frozen-schema JSONL row from a frame and its fused two-hand label.

    Pure (no HOT3D / no I/O) so it can be exercised hermetically. Each hand contributes its
    full-frame pixel keypoints ``[[x, y] * 21]`` when present, else ``null``.
    """
    width, height = interaction_frame.frame_size
    return {
        "sequence_id": interaction_frame.sequence_id,
        "participant_id": interaction_frame.participant_id,
        "timestamp_ns": interaction_frame.timestamp_ns,
        "frame_index": interaction_frame.frame_index,
        "frame_size": [int(width), int(height)],
        "two_hand_label": two_hand_label,
        "keypoints_frame_left": _hand_keypoints(interaction_frame, HAND_LEFT),
        "keypoints_frame_right": _hand_keypoints(interaction_frame, HAND_RIGHT),
    }


def _hand_keypoints(
    interaction_frame: InteractionFrame,
    handedness: str,
) -> list[list[float]] | None:
    observation = interaction_frame.hands.get(handedness)
    if observation is None or observation.keypoints_frame is None:
        return None
    return [[float(x), float(y)] for x, y in observation.keypoints_frame]


def write_two_hand_rows(
    interaction_frames: Iterable[InteractionFrame],
    labeler: Hot3dInteractionLabeler,
    output_path: Path,
) -> Counter[str]:
    """Stream frames+labels to JSONL and return per-class ``two_hand_label`` counts.

    The frame stream is teed once: one branch feeds the labeler, the other supplies the geometry
    for the row. The labeler is strictly 1:1 (one label per frame, no lookahead), so the tee buffer
    stays O(1) and nothing is materialized in memory. The output file is opened lazily, only once
    the first frame/label pair is in hand, so an empty or unreadable HOT3D source (which surfaces as
    an exception while pulling the first frame) never leaves a misleading 0-byte file behind.
    """
    frames_for_labels, frames_for_rows = itertools.tee(interaction_frames)
    labels: Iterable[FrameInteractionLabels] = labeler.iter_label_frames(frames_for_labels)

    class_counts: Counter[str] = Counter()
    written = 0
    pairs = zip(frames_for_rows, labels, strict=True)
    first_pair = next(pairs, None)
    if first_pair is None:
        return class_counts

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for frame, label in itertools.chain([first_pair], pairs):
            row = build_two_hand_row(frame, label.two_hand_label)
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            class_counts[label.two_hand_label] += 1
            written += 1
            if written % PROGRESS_INTERVAL == 0:
                logger.info("wrote %s frames so far", written)
    return class_counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract per-frame BOTH-hands full-frame keypoints plus the fused two-hand interaction "
            "label from HOT3D VRS sequences into a JSONL the two-hand dataset reads."
        )
    )
    parser.add_argument(
        "--data-root",
        default=DEFAULT_DATA_ROOT,
        help=f"HOT3D root containing P####_<hash> sequence folders (default: {DEFAULT_DATA_ROOT})",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"output JSONL path (default: {DEFAULT_OUT})",
    )
    parser.add_argument("--stream-id", default=ARIA_RGB_STREAM_ID, help="HOT3D camera stream id")
    parser.add_argument("--hot3d-repo-root", help="path to the inner hot3d repo root")
    parser.add_argument("--frame-stride", type=int, default=1, help="keep every Nth HOT3D frame")
    parser.add_argument("--max-frames", type=int, help="optional cap for smoke runs")
    parser.add_argument(
        "--min-visible-keypoints",
        type=int,
        default=MIN_VISIBLE_KEYPOINTS_DEFAULT,
        help="minimum projected keypoints required to keep a hand observation",
    )
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="disable depth-aware thumb/index pinch gating",
    )
    # Pass-through of the labeler's two-hand thresholds (defaults match InteractionLabelerConfig).
    parser.add_argument("--two-hand-window-frames", type=int, default=12)
    parser.add_argument("--zoom-threshold", type=float, default=0.03)
    parser.add_argument("--rotate-threshold", type=float, default=0.12)
    parser.add_argument("--pan-threshold", type=float, default=0.04)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s:%(message)s")

    sequence_dirs = find_sequence_dirs(args.data_root)
    if not sequence_dirs:
        logger.error(
            "no HOT3D sequence directories found under %s; the two-hand model can still train on "
            "synthetic motion, but real keypoints require HOT3D on disk",
            args.data_root,
        )
        sys.exit(1)

    logger.info("extracting two-hand keypoints from %s HOT3D sequences", len(sequence_dirs))
    config = InteractionLabelerConfig(
        two_hand_window_frames=args.two_hand_window_frames,
        zoom_threshold=args.zoom_threshold,
        rotate_threshold=args.rotate_threshold,
        pan_threshold=args.pan_threshold,
    )
    labeler = Hot3dInteractionLabeler(config=config)
    output_path = Path(args.out)

    try:
        interaction_frames = iter_hot3d_interaction_frames(
            sequence_dirs,
            stream_id=args.stream_id,
            hot3d_repo_root=args.hot3d_repo_root,
            frame_stride=args.frame_stride,
            include_depth=not args.no_depth,
            min_visible_keypoints=args.min_visible_keypoints,
            max_frames=args.max_frames,
        )
        class_counts = write_two_hand_rows(interaction_frames, labeler, output_path)
    except ImportError as exc:
        logger.error(
            "HOT3D reader stack unavailable (projectaria_tools / hot3d not importable): %s; "
            "install the HOT3D environment or train the two-hand model on synthetic motion",
            exc,
        )
        sys.exit(1)
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        logger.error("HOT3D data absent or unreadable under %s: %s", args.data_root, exc)
        sys.exit(1)

    total = int(sum(class_counts.values()))
    if total == 0:
        logger.error("no frames extracted from %s; nothing written", args.data_root)
        sys.exit(1)

    logger.info("wrote %s two-hand keypoint rows to %s", total, output_path)
    for class_name in TWO_HAND_INTERACTION_CLASSES:
        logger.info("  %-20s %s", class_name, class_counts.get(class_name, 0))


if __name__ == "__main__":
    main()
