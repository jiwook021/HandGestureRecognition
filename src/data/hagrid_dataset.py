"""HaGRID discrete hand-gesture classification dataset (read directly, no cache).

This loader produces ``(crop, label)`` training samples for the gesture classifier
(:class:`~src.models.gesture.GestureClassifier`). It mirrors the HOT3D loader's crop contract
exactly so the gesture model trains on the SAME input distribution the pose model and the live
worker use: each sample's ``crop`` is a ``[RGB_CHANNELS, CROP_SIZE, CROP_SIZE]`` float tensor in
``[0, 1]`` (CHW, RGB), produced via :func:`src.contracts.square_and_pad` + ``cv2.resize``.

Dataset layout (HaGRID sample-500k-384p)
----------------------------------------
* images: ``<images_dir>/train_val_<class>/<image_id>.jpg``
* annotations: ``<annotations_dir>/<class>.json`` — a dict keyed by ``image_id`` whose values are
  ``{"bboxes": [[x, y, w, h] normalized top-left xywh], "labels": ["<class>"],
  "leading_hand": "right"|"left", "leading_conf": float, "user_id": "<hash>"}``.

The class label id is ``GESTURE_CLASSES.index(<class>)`` so ids stay aligned to the single
contract ordering even though only 18 of the 19 classes ship images (``no_gesture`` has none).

Train/val split is deterministic and SUBJECT-DISJOINT: it is a pure predicate of ``user_id`` and
``seed`` (stable ``hashlib.sha256``, never the process-salted builtin ``hash``), so the same
``user_id`` is never present in both splits regardless of how many images that user contributed.

Caching note: ``src.data.cache_dataset.build_cache`` expects a ``{crop, keypoints, visibility}``
schema; gesture samples carry ``{crop, label}`` instead, so this dataset is consumed DIRECTLY by
the training loop (read from disk per ``__getitem__``) and is NOT cache-compatible.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import cv2  # type: ignore[import-untyped]
import torch
from torch.utils.data import Dataset

from src.contracts import CROP_SIZE, GESTURE_CLASSES, square_and_pad
from src.data.hot3d_dataset import PIXEL_MAX, RGB_CHANNELS, SAMPLE_KEY_CROP

if TYPE_CHECKING:  # only for static typing — never imported at runtime
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Public names required by the spec / shared keys (no magic strings leak into bodies below)      #
# --------------------------------------------------------------------------------------------- #
GESTURE_IMAGE_SUBDIR_PREFIX: str = "train_val_"  # ``<images_dir>/train_val_<class>/<image_id>.jpg``
SAMPLE_KEY_LABEL: str = "label"  # integer class id in the returned sample dict

# Annotation JSON field names (named so the literals appear exactly once).
_ANN_KEY_BBOXES: str = "bboxes"
_ANN_KEY_LABELS: str = "labels"
_ANN_KEY_USER_ID: str = "user_id"

# Split names accepted by ``__init__``.
SPLIT_TRAIN: str = "train"
SPLIT_VAL: str = "val"
_VALID_SPLITS: frozenset[str] = frozenset({SPLIT_TRAIN, SPLIT_VAL})

# Number of float positions in a normalized ``[x, y, w, h]`` HaGRID bbox.
_BBOX_XYWH_LEN: int = 4

# sha256 produces 256 bits; dividing the integer digest by 2**256 maps a ``user_id`` to a stable
# fraction in ``[0, 1)`` used for the subject-disjoint split (no process-salted ``hash``).
_SHA256_SPACE: int = 1 << 256


def _user_is_val(user_id: str, seed: int, val_fraction: float) -> bool:
    """Return whether ``user_id`` belongs to the validation split (stable across processes/runs).

    The decision is a pure function of ``(seed, user_id)`` so every image from one user lands on
    the same side — the property that makes the split subject-disjoint.
    """
    digest = hashlib.sha256(f"{seed}:{user_id}".encode()).hexdigest()
    fraction = int(digest, 16) / _SHA256_SPACE
    return fraction < val_fraction


class HagridGestureDataset(Dataset[dict[str, torch.Tensor | int]]):
    """Map-style HaGRID gesture dataset yielding ``{crop, label}`` samples.

    Each sample is ``{SAMPLE_KEY_CROP: [3, CROP_SIZE, CROP_SIZE] float in [0, 1],
    SAMPLE_KEY_LABEL: int}``. The crop is the leading-hand region (first bbox), squared + padded
    by :func:`square_and_pad` and resized to ``CROP_SIZE`` — matching the HOT3D loader's crop
    contract so the gesture model shares the pose model's input distribution.
    """

    def __init__(
        self,
        annotations_dir: str | Path,
        images_dir: str | Path,
        split: str = SPLIT_TRAIN,
        val_fraction: float = 0.1,
        seed: int = 0,
    ) -> None:
        if split not in _VALID_SPLITS:
            raise ValueError(f"split must be one of {sorted(_VALID_SPLITS)}; got {split!r}")
        self._annotations_dir = Path(annotations_dir)
        self._images_dir = Path(images_dir)
        self._split = split
        self._val_fraction = val_fraction
        self._seed = seed
        self.class_names: tuple[str, ...] = GESTURE_CLASSES
        # Each record is (image_path, bbox_xywh_norm, label_idx, user_id). ``user_id`` is retained
        # so the split is introspectable (and testable) by callers.
        self.samples: list[tuple[Path, tuple[float, float, float, float], int, str]] = (
            self._build_index()
        )

    def _build_index(
        self,
    ) -> list[tuple[Path, tuple[float, float, float, float], int, str]]:
        """Walk each class's ``<class>.json`` and build the flat, split-filtered sample index.

        Classes without an annotation file (e.g. ``no_gesture``) are skipped; entries with empty
        bboxes/labels, missing image files, or belonging to the other split are dropped.
        """
        records: list[tuple[Path, tuple[float, float, float, float], int, str]] = []
        for label_idx, class_name in enumerate(GESTURE_CLASSES):
            ann_path = self._annotations_dir / f"{class_name}.json"
            if not ann_path.is_file():
                logger.info("no annotation file for class %r; skipping", class_name)
                continue
            class_image_dir = self._images_dir / f"{GESTURE_IMAGE_SUBDIR_PREFIX}{class_name}"
            with ann_path.open(encoding="utf-8") as handle:
                annotations = json.load(handle)
            for image_id, entry in annotations.items():
                record = self._record_for(
                    image_id, entry, class_image_dir, label_idx
                )
                if record is not None:
                    records.append(record)
        logger.info("HagridGestureDataset[%s]: %d samples", self._split, len(records))
        return records

    def _record_for(
        self,
        image_id: str,
        entry: dict[str, object],
        class_image_dir: Path,
        label_idx: int,
    ) -> tuple[Path, tuple[float, float, float, float], int, str] | None:
        """Validate one annotation entry; return its record or ``None`` if it should be skipped."""
        bboxes = entry.get(_ANN_KEY_BBOXES) or []
        labels = entry.get(_ANN_KEY_LABELS) or []
        if not isinstance(bboxes, list) or not isinstance(labels, list) or not bboxes or not labels:
            return None
        user_id = str(entry.get(_ANN_KEY_USER_ID, ""))
        if _user_is_val(user_id, self._seed, self._val_fraction) != (self._split == SPLIT_VAL):
            return None
        leading_bbox = bboxes[0]
        if not isinstance(leading_bbox, list) or len(leading_bbox) != _BBOX_XYWH_LEN:
            return None
        image_path = class_image_dir / f"{image_id}.jpg"
        if not image_path.is_file():
            return None
        bbox_xywh = (
            float(leading_bbox[0]),
            float(leading_bbox[1]),
            float(leading_bbox[2]),
            float(leading_bbox[3]),
        )
        return image_path, bbox_xywh, label_idx, user_id

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        # -> {crop: [RGB_CHANNELS, CROP_SIZE, CROP_SIZE] float in [0, 1], label: int}
        """Load the image, crop the leading hand, and normalize to the gesture sample contract."""
        image_path, bbox_xywh, label_idx, _user_id = self.samples[index]
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"failed to read HaGRID image: {image_path}")
        image_height, image_width = image_bgr.shape[0], image_bgr.shape[1]

        bbox_xyxy = self._bbox_xywh_norm_to_pixel_xyxy(bbox_xywh, image_width, image_height)
        left, top, right, bottom = square_and_pad(bbox_xyxy, image_width, image_height)

        crop_bgr = image_bgr[top:bottom, left:right]
        crop_resized = cv2.resize(
            crop_bgr, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR
        )
        crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)
        crop_chw = (
            torch.from_numpy(crop_rgb).permute(2, 0, 1).contiguous().float() / PIXEL_MAX
        )
        if crop_chw.shape != (RGB_CHANNELS, CROP_SIZE, CROP_SIZE):
            raise ValueError(
                f"crop has shape {tuple(crop_chw.shape)}; "
                f"expected {(RGB_CHANNELS, CROP_SIZE, CROP_SIZE)}"
            )
        return {SAMPLE_KEY_CROP: crop_chw, SAMPLE_KEY_LABEL: int(label_idx)}

    @staticmethod
    def _bbox_xywh_norm_to_pixel_xyxy(
        bbox_xywh: Sequence[float],
        image_width: int,
        image_height: int,
    ) -> tuple[float, float, float, float]:
        """Convert a normalized top-left ``[x, y, w, h]`` bbox to pixel ``(x1, y1, x2, y2)``."""
        x_norm, y_norm, w_norm, h_norm = bbox_xywh
        x_min = x_norm * image_width
        y_min = y_norm * image_height
        x_max = (x_norm + w_norm) * image_width
        y_max = (y_norm + h_norm) * image_height
        return x_min, y_min, x_max, y_max
