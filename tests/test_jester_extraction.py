"""Tests for the Jester keypoint-extraction CLI helpers (label filtering + manifest writing).

Hermetic: no real Jester data and no MediaPipe — the only MediaPipe-dependent parts (the landmarker
builder and per-clip extraction) are stubbed, so these exercise the filtering + manifest logic only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import src.extract_jester_keypoints as ex

_FEATURE_DIM: int = 42
_NUM_FRAMES: int = 4


def test_filter_only_mapped_keeps_mapped_and_idle_labels() -> None:
    """``--only-mapped`` drops labels absent from JESTER_TO_DYNAMIC but keeps idle-mapped ones."""
    pairs = [
        ("a", "Swiping Left"),       # mapped -> swipe_left
        ("b", "Stop Sign"),          # unmapped -> dropped
        ("c", "No gesture"),         # explicitly mapped -> idle (kept)
        ("d", "Drumming Fingers"),   # unmapped -> dropped
    ]
    out = ex._filter_clip_labels(pairs, only_mapped=True, per_class_cap=None)
    assert out == [("a", "Swiping Left"), ("c", "No gesture")]


def test_filter_per_class_cap_bounds_each_label() -> None:
    """``--per-class-cap`` keeps at most N per label, first-encountered, preserving order."""
    pairs = [
        ("1", "Swiping Left"),
        ("2", "Swiping Left"),
        ("3", "Swiping Left"),
        ("4", "Swiping Up"),
    ]
    out = ex._filter_clip_labels(pairs, only_mapped=False, per_class_cap=2)
    assert out == [("1", "Swiping Left"), ("2", "Swiping Left"), ("4", "Swiping Up")]


def test_filter_defaults_are_a_noop() -> None:
    """With both filters off the clip list passes through unchanged (backward compatible)."""
    pairs = [("1", "Anything"), ("2", "Else")]
    assert ex._filter_clip_labels(pairs, only_mapped=False, per_class_cap=None) == pairs


def test_read_clip_labels_parses_semicolon_csv(tmp_path: Path) -> None:
    """The labels CSV is parsed into (clip_id, label) pairs, skipping blank lines."""
    csv = tmp_path / "labels.csv"
    csv.write_text("1;Swiping Left\n\n2;No gesture\n", encoding="utf-8")
    assert ex._read_clip_labels(csv) == [("1", "Swiping Left"), ("2", "No gesture")]


def test_extract_all_filters_and_writes_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end: filtered clips are extracted, saved as [T, 42] npy, listed in the manifest."""
    root = tmp_path / "jester"
    root.mkdir()
    (root / "labels.csv").write_text(
        "1;Swiping Left\n2;Stop Sign\n3;Swiping Left\n4;Swiping Left\n",
        encoding="utf-8",
    )
    for clip_id in ("1", "2", "3", "4"):
        (root / clip_id).mkdir()

    # Stub the MediaPipe-dependent parts: a sentinel landmarker and a fixed per-clip trajectory.
    monkeypatch.setattr(
        "src.localize.hand_localizer.build_image_landmarker", lambda model_path: object()
    )
    monkeypatch.setattr(
        ex,
        "_extract_clip",
        lambda clip_dir, landmarker: np.zeros((_NUM_FRAMES, _FEATURE_DIM), dtype=np.float32),
    )

    out_dir = tmp_path / "kp"
    manifest_path = ex.extract_all(str(root), str(out_dir), only_mapped=True, per_class_cap=2)

    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = [entry[ex.MANIFEST_KEY_LABEL] for entry in entries]
    # "Stop Sign" dropped (unmapped); "Swiping Left" capped at 2.
    assert labels == ["Swiping Left", "Swiping Left"]
    for entry in entries:
        npy_path = out_dir / entry[ex.MANIFEST_KEY_NPY_PATH]
        assert npy_path.is_file()
        assert np.load(npy_path).shape == (_NUM_FRAMES, _FEATURE_DIM)
