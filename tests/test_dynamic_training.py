"""Tests for dynamic-gesture training helpers: class weighting + a CPU smoke train.

Hermetic: tiny synthetic clips / hand-written Jester manifests, CPU only, no real data. The
confusion report is redirected into ``tmp_path`` so the smoke train leaves nothing in ``logs/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import src.models.dynamic_gesture  # noqa: F401  (populate MODEL_REGISTRY via @register)
import src.train_dynamic_gesture as tdg
from src.contracts import NUM_DYNAMIC_GESTURE_CLASSES
from src.data.dynamic_gesture_dataset import (
    KEYPOINT_FEATURE_DIM,
    MANIFEST_FILENAME,
    MANIFEST_KEY_LABEL,
    MANIFEST_KEY_NPY_PATH,
    JesterKeypointDataset,
)

_TINY_SEQ_LEN: int = 4


def test_class_weights_inverse_frequency() -> None:
    """A rarer class gets a proportionally larger weight; an absent class gets exactly zero."""
    labels = [0, 0, 0, 1]  # class 0 thrice, class 1 once, the rest absent
    weights = tdg._class_weights(labels, NUM_DYNAMIC_GESTURE_CLASSES)
    assert weights.shape == (NUM_DYNAMIC_GESTURE_CLASSES,)
    assert float(weights[1]) > float(weights[0]) > 0.0
    assert float(weights[2]) == 0.0  # absent class -> zero (no divide-by-zero / inf)
    # Inverse-frequency: w0 / w1 == count1 / count0 == 1/3.
    assert abs(float(weights[0]) / float(weights[1]) - (1.0 / 3.0)) < 1e-6


def test_class_weights_uniform_when_counts_balanced() -> None:
    """Equal class counts yield ~1.0 weight for every present class (no-op for balanced data)."""
    labels = [0, 1, 2, 3, 0, 1, 2, 3]
    weights = tdg._class_weights(labels, NUM_DYNAMIC_GESTURE_CLASSES)
    for present_class in (0, 1, 2, 3):
        assert abs(float(weights[present_class]) - 1.0) < 1e-6
    for absent_class in (4, 5, 6, 7):
        assert float(weights[absent_class]) == 0.0


def _write_tiny_jester_manifest(root: Path, labels: list[str]) -> None:
    """Write a minimal extracted-keypoint dir: one [T, 42] npy per label + a manifest.json."""
    root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str]] = []
    for index, label in enumerate(labels):
        npy_name = f"clip_{index}.npy"
        np.save(root / npy_name, np.zeros((_TINY_SEQ_LEN, KEYPOINT_FEATURE_DIM), dtype=np.float32))
        manifest.append({MANIFEST_KEY_NPY_PATH: npy_name, MANIFEST_KEY_LABEL: label})
    (root / MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")


def test_training_labels_from_jester_dataset_and_subset(tmp_path: Path) -> None:
    """``_training_labels`` recovers labels for a full dataset and a random_split Subset."""
    root = tmp_path / "kp"
    _write_tiny_jester_manifest(root, ["Swiping Left", "No gesture", "Stop Sign"])
    dataset = JesterKeypointDataset(str(root), seq_len=_TINY_SEQ_LEN)

    assert tdg._training_labels(dataset) == dataset.labels()

    subset = torch.utils.data.Subset(dataset, [2, 0])
    assert tdg._training_labels(subset) == [dataset.labels()[2], dataset.labels()[0]]


def test_smoke_train_cpu_writes_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 1-epoch CPU train through main() (balanced weighting) completes and writes a checkpoint."""
    monkeypatch.setattr(
        tdg, "CONFUSION_REPORT_TEMPLATE", str(tmp_path / "{model}_confusion.json")
    )
    output = tmp_path / "model.pt"
    return_code = tdg.main(
        [
            "--model", "dynamic_gru",
            "--epochs", "1",
            "--device", "cpu",
            "--num-synthetic", "64",
            "--batch-size", "8",
            "--num-workers", "0",
            "--seq-len", "8",
            "--class-weighting", "balanced",
            "--output", str(output),
        ]
    )
    assert return_code == 0
    assert output.is_file()
    payload = torch.load(output, map_location="cpu", weights_only=False)
    assert payload[tdg.CKPT_KEY_MODEL_NAME] == "dynamic_gru"
