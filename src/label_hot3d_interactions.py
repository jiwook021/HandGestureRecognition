"""CLI for generating Apple-Vision-Pro-style pseudo-labels from HOT3D sequences."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterable
from pathlib import Path

from src.data.hot3d_dataset import ARIA_RGB_STREAM_ID, find_sequence_dirs
from src.data.hot3d_interaction_labels import (
    MIN_VISIBLE_KEYPOINTS_DEFAULT,
    FrameInteractionLabels,
    Hot3dInteractionLabeler,
    InteractionFrame,
    InteractionLabelerConfig,
    iter_hot3d_interaction_frames,
    load_interaction_frame_jsonl,
    write_label_csv,
    write_label_jsonl,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic frame-level AVP-style interaction pseudo-labels from HOT3D "
            "VRS sequences or an intermediate frame-geometry JSONL file."
        )
    )
    source = parser.add_mutually_exclusive_group(required=False)
    source.add_argument(
        "--data-root",
        default="data/hot3d",
        help="HOT3D root containing P####_<hash> sequence folders (default: data/hot3d)",
    )
    source.add_argument(
        "--input-jsonl",
        help="optional intermediate JSONL of InteractionFrame geometry records",
    )
    parser.add_argument(
        "--out",
        default="data/hot3d_avp_interaction_labels.jsonl",
        help="output label file path",
    )
    parser.add_argument(
        "--format",
        choices=("jsonl", "csv"),
        default="jsonl",
        help="label output format",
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
    parser.add_argument("--single-window-frames", type=int, default=16)
    parser.add_argument("--pinch-threshold", type=float, default=0.12)
    parser.add_argument("--hold-frames", type=int, default=18)
    parser.add_argument("--double-tap-frames", type=int, default=14)
    parser.add_argument("--click-max-frames", type=int, default=8)
    parser.add_argument("--drag-threshold", type=float, default=0.04)
    parser.add_argument("--z-scale", type=float, default=1.0)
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

    config = InteractionLabelerConfig(
        single_window_frames=args.single_window_frames,
        pinch_threshold=args.pinch_threshold,
        hold_frames=args.hold_frames,
        double_tap_frames=args.double_tap_frames,
        click_max_frames=args.click_max_frames,
        drag_threshold=args.drag_threshold,
        z_scale=args.z_scale,
        two_hand_window_frames=args.two_hand_window_frames,
        zoom_threshold=args.zoom_threshold,
        rotate_threshold=args.rotate_threshold,
        pan_threshold=args.pan_threshold,
    )
    frames = _load_frames(args)
    labels = Hot3dInteractionLabeler(config=config).iter_label_frames(frames)
    row_count = _write_labels(labels, Path(args.out), args.format)
    logger.info("wrote %s HOT3D interaction label rows to %s", row_count, args.out)


def _load_frames(args: argparse.Namespace) -> Iterable[InteractionFrame]:
    if args.input_jsonl:
        return load_interaction_frame_jsonl(args.input_jsonl)

    sequence_dirs = find_sequence_dirs(args.data_root)
    if not sequence_dirs:
        raise FileNotFoundError(f"no HOT3D sequence directories found under {args.data_root}")
    logger.info("labeling %s HOT3D sequences from %s", len(sequence_dirs), args.data_root)
    return iter_hot3d_interaction_frames(
        sequence_dirs,
        stream_id=args.stream_id,
        hot3d_repo_root=args.hot3d_repo_root,
        frame_stride=args.frame_stride,
        include_depth=not args.no_depth,
        min_visible_keypoints=args.min_visible_keypoints,
        max_frames=args.max_frames,
    )


def _write_labels(
    labels: Iterable[FrameInteractionLabels],
    output_path: Path,
    output_format: str,
) -> int:
    if output_format == "csv":
        return write_label_csv(labels, output_path)
    return write_label_jsonl(labels, output_path)


if __name__ == "__main__":
    main()
