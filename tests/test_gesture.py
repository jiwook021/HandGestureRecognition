"""Tests for the gesture classifier model and the HaGRID gesture dataset.

The model tests and the synthetic-dataset tests are fully hermetic: they build tiny tensors and a
tmp_path fixture (one class dir + one annotation json + generated jpgs) and never touch the real
HaGRID download. The single real-data test is marked ``@pytest.mark.dataset`` and skips when the
HaGRID sample is absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2  # type: ignore[import-untyped]
import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ``src.models.gesture`` is imported for its ``@register("gesture_cnn")`` side effect (it populates
# MODEL_REGISTRY at import time); the others supply names used directly below.
import src.models.gesture  # noqa: E402, F401
from src.contracts import (  # noqa: E402
    CROP_SIZE,
    GESTURE_CLASSES,
    NUM_GESTURE_CLASSES,
)
from src.data.hagrid_dataset import (  # noqa: E402
    GESTURE_IMAGE_SUBDIR_PREFIX,
    SAMPLE_KEY_LABEL,
    HagridGestureDataset,
)
from src.data.hot3d_dataset import SAMPLE_KEY_CROP  # noqa: E402
from src.models.base import MODEL_REGISTRY, ModelConfig, build_model  # noqa: E402

GESTURE_MODEL_NAME = "gesture_cnn"
RGB_CHANNELS = 3
TEST_BATCH = 2
TEST_FEAT_DIM = 16
# A HaGRID sample image is 384p; any small size exercises the resize-to-CROP_SIZE path.
SYNTHETIC_IMAGE_SIDE = 64
# The single annotated bbox occupies the image center as normalized top-left [x, y, w, h].
CENTER_BBOX_XYWH = [0.25, 0.25, 0.5, 0.5]

_REAL_ANN_DIR = _REPO_ROOT / "data/hagrid/hagrid-sample-500k-384p/ann_train_val"
_REAL_IMG_DIR = _REPO_ROOT / "data/hagrid/hagrid-sample-500k-384p/hagrid_500k"


@pytest.fixture
def gesture_config() -> ModelConfig:
    """A tiny frozen config for the gesture classifier (small backbone width)."""
    return ModelConfig(crop_size=CROP_SIZE, feat_dim=TEST_FEAT_DIM)


def _write_image(path: Path) -> None:
    """Write a small random BGR jpg at ``path`` (parent dirs created)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.randint(
        0, 256, size=(SYNTHETIC_IMAGE_SIDE, SYNTHETIC_IMAGE_SIDE, RGB_CHANNELS), dtype=np.uint8
    )
    cv2.imwrite(str(path), pixels)


def _build_fixture(
    tmp_path: Path,
    class_name: str,
    entries: dict[str, dict[str, object]],
) -> tuple[Path, Path]:
    """Write one ``<class>.json`` and the referenced jpgs; return ``(ann_dir, img_dir)``."""
    ann_dir = tmp_path / "ann"
    img_dir = tmp_path / "img"
    ann_dir.mkdir(parents=True, exist_ok=True)
    (ann_dir / f"{class_name}.json").write_text(json.dumps(entries), encoding="utf-8")
    class_img_dir = img_dir / f"{GESTURE_IMAGE_SUBDIR_PREFIX}{class_name}"
    for image_id in entries:
        _write_image(class_img_dir / f"{image_id}.jpg")
    return ann_dir, img_dir


# --------------------------------------------------------------------------------------------- #
# Model                                                                                          #
# --------------------------------------------------------------------------------------------- #
def test_registry_contains_gesture_cnn() -> None:
    assert GESTURE_MODEL_NAME in MODEL_REGISTRY


def test_forward_shape(gesture_config: ModelConfig) -> None:
    model = build_model(GESTURE_MODEL_NAME, gesture_config)
    model.eval()
    crops = torch.rand(TEST_BATCH, RGB_CHANNELS, CROP_SIZE, CROP_SIZE)
    with torch.inference_mode():
        logits = model(crops)
    assert logits.shape == (TEST_BATCH, NUM_GESTURE_CLASSES)
    assert logits.shape[1] == len(GESTURE_CLASSES)


def test_gradients_flow(gesture_config: ModelConfig) -> None:
    model = build_model(GESTURE_MODEL_NAME, gesture_config)
    model.train()
    crops = torch.rand(TEST_BATCH, RGB_CHANNELS, CROP_SIZE, CROP_SIZE)
    targets = torch.zeros(TEST_BATCH, dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(model(crops), targets)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads, "model has no trainable parameters"
    assert all(grad is not None for grad in grads)
    assert any(grad.abs().sum().item() > 0.0 for grad in grads)


# --------------------------------------------------------------------------------------------- #
# Synthetic dataset                                                                              #
# --------------------------------------------------------------------------------------------- #
def test_sample_schema_shape_and_label(tmp_path: Path) -> None:
    class_name = GESTURE_CLASSES[2]  # "fist" — an arbitrary class that ships images in HaGRID
    expected_label = GESTURE_CLASSES.index(class_name)
    entries = {
        "img_a": {
            "bboxes": [CENTER_BBOX_XYWH],
            "labels": [class_name],
            "leading_hand": "right",
            "leading_conf": 1.0,
            "user_id": "user_only_in_one_split",
        }
    }
    ann_dir, img_dir = _build_fixture(tmp_path, class_name, entries)
    # val_fraction=1.0 forces every user into the requested split so the fixture is non-empty
    # regardless of where the hash lands.
    dataset = HagridGestureDataset(ann_dir, img_dir, split="val", val_fraction=1.0)
    assert dataset.class_names == GESTURE_CLASSES
    assert len(dataset) == 1
    sample = dataset[0]
    crop = sample[SAMPLE_KEY_CROP]
    assert isinstance(crop, torch.Tensor)
    assert crop.shape == (RGB_CHANNELS, CROP_SIZE, CROP_SIZE)
    assert crop.dtype == torch.float32
    assert float(crop.min()) >= 0.0
    assert float(crop.max()) <= 1.0
    label = sample[SAMPLE_KEY_LABEL]
    assert isinstance(label, int)
    assert label == expected_label


def test_skips_empty_and_missing(tmp_path: Path) -> None:
    class_name = GESTURE_CLASSES[0]
    entries = {
        "good": {
            "bboxes": [CENTER_BBOX_XYWH],
            "labels": [class_name],
            "user_id": "u_good",
        },
        "empty_bbox": {"bboxes": [], "labels": [class_name], "user_id": "u_empty"},
        "ghost": {"bboxes": [CENTER_BBOX_XYWH], "labels": [class_name], "user_id": "u_ghost"},
    }
    ann_dir, img_dir = _build_fixture(tmp_path, class_name, entries)
    # "ghost" is annotated but its image is absent — delete the jpg the fixture wrote so the
    # missing-file skip branch (Path.is_file() guard) is exercised.
    class_img_dir = img_dir / f"{GESTURE_IMAGE_SUBDIR_PREFIX}{class_name}"
    (class_img_dir / "ghost.jpg").unlink()
    dataset = HagridGestureDataset(ann_dir, img_dir, split="val", val_fraction=1.0)
    # "empty_bbox" is dropped (no bbox) and "ghost" is dropped (no image); only "good" survives.
    assert len(dataset) == 1
    assert dataset.samples[0][0].stem == "good"


def test_subject_disjoint_split(tmp_path: Path) -> None:
    class_name = GESTURE_CLASSES[1]
    # Two users, each owning several image_ids. The split must place every image of one user on a
    # single side, and the two user sets must not intersect across splits — regardless of how the
    # hash lands each user.
    stem_to_user = {
        "ua_0": "user_alpha",
        "ua_1": "user_alpha",
        "ua_2": "user_alpha",
        "ub_0": "user_beta",
        "ub_1": "user_beta",
        "ub_2": "user_beta",
    }
    entries: dict[str, dict[str, object]] = {
        stem: {
            "bboxes": [CENTER_BBOX_XYWH],
            "labels": [class_name],
            "user_id": user_id,
        }
        for stem, user_id in stem_to_user.items()
    }
    ann_dir, img_dir = _build_fixture(tmp_path, class_name, entries)

    train_ds = HagridGestureDataset(ann_dir, img_dir, split="train", val_fraction=0.5, seed=0)
    val_ds = HagridGestureDataset(ann_dir, img_dir, split="val", val_fraction=0.5, seed=0)

    train_users = {stem_to_user[rec[0].stem] for rec in train_ds.samples}
    val_users = {stem_to_user[rec[0].stem] for rec in val_ds.samples}

    # No user appears on both sides, and the partition covers all retained samples.
    assert train_users.isdisjoint(val_users)
    assert len(train_ds) + len(val_ds) == len(stem_to_user)
    # Every retained sample of a user is on that user's single side: verify per-user homogeneity.
    for dataset, expected_users in ((train_ds, train_users), (val_ds, val_users)):
        for record in dataset.samples:
            assert stem_to_user[record[0].stem] in expected_users


def test_invalid_split_raises(tmp_path: Path) -> None:
    class_name = GESTURE_CLASSES[0]
    entries = {"x": {"bboxes": [CENTER_BBOX_XYWH], "labels": [class_name], "user_id": "u"}}
    ann_dir, img_dir = _build_fixture(tmp_path, class_name, entries)
    with pytest.raises(ValueError, match="split"):
        HagridGestureDataset(ann_dir, img_dir, split="trainval")


# --------------------------------------------------------------------------------------------- #
# Real data (opt-in)                                                                             #
# --------------------------------------------------------------------------------------------- #
@pytest.mark.dataset
def test_real_hagrid_sample() -> None:
    if not _REAL_ANN_DIR.is_dir() or not _REAL_IMG_DIR.is_dir():
        pytest.skip("HaGRID sample not present on disk")
    dataset = HagridGestureDataset(_REAL_ANN_DIR, _REAL_IMG_DIR, split="train")
    assert len(dataset) > 0
    sample = dataset[0]
    crop = sample[SAMPLE_KEY_CROP]
    assert isinstance(crop, torch.Tensor)
    assert crop.shape == (RGB_CHANNELS, CROP_SIZE, CROP_SIZE)
    assert float(crop.min()) >= 0.0
    assert float(crop.max()) <= 1.0
    label = sample[SAMPLE_KEY_LABEL]
    assert isinstance(label, int)
    assert 0 <= label < NUM_GESTURE_CLASSES
