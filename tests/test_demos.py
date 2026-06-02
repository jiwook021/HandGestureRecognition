"""Hermetic argparse / import tests for the offline image and video demos.

These tests import the two demo modules (which import ``cv2`` / ``numpy`` at module top but defer
``onnxruntime`` / ``mediapipe`` lazily) and exercise only their pure ``parse_args`` so
no model, image, or video is touched. They guard the new ``--pose-provider`` flag (wired through to
the live :mod:`src.inference.pose_providers` factory) and the unchanged CNN default.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import demo_image, demo_video  # noqa: E402
from src.inference.pose_providers import LIVE_PROVIDER_NAMES, PROVIDER_CNN  # noqa: E402


def test_demo_image_pose_provider_defaults_to_cnn() -> None:
    """The image demo's --pose-provider defaults to cnn (the legacy ONNX path)."""
    args = demo_image.parse_args(["--image", "x.png"])
    assert args.pose_provider == PROVIDER_CNN


def test_demo_image_pose_provider_accepts_each_live_name() -> None:
    """Every live provider name is a valid --pose-provider choice for the image demo."""
    for name in LIVE_PROVIDER_NAMES:
        args = demo_image.parse_args(["--image", "x.png", "--pose-provider", name])
        assert args.pose_provider == name


def test_demo_video_pose_provider_defaults_to_cnn() -> None:
    """The video demo's --pose-provider defaults to cnn (the legacy ONNX path)."""
    args = demo_video.parse_args(["--video", "x.mp4"])
    assert args.pose_provider == PROVIDER_CNN


def test_demo_video_pose_provider_accepts_each_live_name() -> None:
    """Every live provider name is a valid --pose-provider choice for the video demo."""
    for name in LIVE_PROVIDER_NAMES:
        args = demo_video.parse_args(["--video", "x.mp4", "--pose-provider", name])
        assert args.pose_provider == name


def test_demo_modules_expose_provider_helpers() -> None:
    """The demos expose the mirror-aware live-provider helpers used by the mediapipe path."""
    assert callable(demo_image.build_live_pose_provider)
    assert callable(demo_image.run_provider_pose_mirrored)
    assert callable(demo_video.run_provider_pose_mirrored)
