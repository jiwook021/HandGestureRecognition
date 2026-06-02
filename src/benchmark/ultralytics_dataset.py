"""Benchmark adapter for the Ultralytics hand-keypoints dataset (YOLO-pose format).

This adapter turns the public Ultralytics hand-keypoints dataset into a stream of
:class:`~src.benchmark.contracts.BenchmarkSample` objects so the HOT3D pose models can be scored
against real human hands using the *exact* training crop convention. It owns no crop / normalize
math of its own — that all lives in :func:`~src.benchmark.contracts.crop_and_normalize_gt`, which
is reused verbatim. This adapter is responsible for one thing only: parsing the dataset's native
on-disk format and handing canonical-order pixel keypoints to that shared contract.

On-disk format (verified against ``data/external/ultralytics_handkeypoints``):

* Layout: ``images/{train,val}/IMG_*.jpg`` and ``labels/{train,val}/IMG_*.txt`` (matched by stem).
* ``data.yaml`` declares ``kpt_shape: [21, 3]`` and ``names: {0: hand}``.
* Each label line is one hand in YOLO-pose format::

      class  cx cy w h  px1 py1 v1  px2 py2 v2  ...  px21 py21 v21

  giving ``1 + 4 + 21*3 = 68`` whitespace-separated fields. ``cx, cy, w, h`` are the normalized
  bounding box (UNUSED here — the crop is rebuilt tightly from the keypoints); ``px, py`` are the
  keypoint coordinates normalized to ``[0, 1]`` of the image width/height; ``v`` is visibility
  (``0`` not labelled, ``1`` labelled-occluded, ``2`` labelled-visible).
* A file may contain multiple lines (multiple hands) — this adapter yields one sample per line.

Keypoint order is standard MediaPipe-Hands (wrist; thumb; index; ...; pinky), byte-identical to
:data:`src.contracts.KEYPOINT_NAMES`, so :data:`CANON_FROM_ULTRALYTICS` is the identity permutation.
The ``flip_idx`` in ``data.yaml`` is the horizontal-flip *augmentation* permutation, NOT the storage
order, and is deliberately ignored. The ``__main__`` overlay is the empirical proof of the order.

numpy + cv2 only; no torch — matching the benchmark contract module.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from src.benchmark.contracts import (
    CANON_FROM_ULTRALYTICS,
    NUM_KEYPOINTS,
    BenchmarkSample,
    crop_and_normalize_gt,
    remap_to_canonical,
)
from src.contracts import CROP_SIZE, SKELETON_EDGES

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers per python-coding-standards.md)                              #
# --------------------------------------------------------------------------------------------- #
BOX_FIELD_COUNT: int = 5  # leading "class cx cy w h" fields before the keypoint block
FIELDS_PER_KEYPOINT: int = 3  # px, py, visibility per keypoint in a YOLO-pose line
COORD_X: int = 0  # column index of the x coordinate within a keypoint triple
COORD_Y: int = 1  # column index of the y coordinate
VIS_COL: int = 2  # column index of the visibility flag
LABELLED_VISIBILITY: float = 0.0  # v strictly above this means the joint is labelled (v in {1, 2})
DEFAULT_SPLIT: str = "val"  # benchmark on the held-out split by default
DATASET_NAME: str = "ultralytics_hand"  # registry name used in MetricResult.dataset

# Default dataset root (repo-relative). Overridable via the constructor.
DEFAULT_DATASET_ROOT: Path = (
    Path(__file__).resolve().parents[2] / "data" / "external" / "ultralytics_handkeypoints"
)

# --------------------------------------------------------------------------------------------- #
# Overlay / montage constants (used only by main(), still named per standards)                   #
# --------------------------------------------------------------------------------------------- #
DEFAULT_OVERLAY_SAMPLES: int = 6  # number of crops drawn into the validation montage
MONTAGE_COLUMNS: int = 3  # crops per montage row
KEYPOINT_RADIUS_PX: int = 3  # drawn keypoint dot radius
SKELETON_THICKNESS_PX: int = 1  # drawn bone thickness
KEYPOINT_COLOR_BGR: tuple[int, int, int] = (0, 0, 255)  # red dots
SKELETON_COLOR_BGR: tuple[int, int, int] = (0, 255, 0)  # green bones
MONTAGE_PAD_PX: int = 4  # white gutter between montage cells
WHITE_BGR: tuple[int, int, int] = (255, 255, 255)
DEFAULT_OVERLAY_PATH: Path = (
    Path(__file__).resolve().parents[2] / "validation" / "ultralytics_overlay.png"
)

_FIELDS_PER_LINE: int = BOX_FIELD_COUNT + NUM_KEYPOINTS * FIELDS_PER_KEYPOINT


class UltralyticsHandBenchmark:
    """Iterable adapter over one split of the Ultralytics hand-keypoints dataset.

    Each iteration step yields a :class:`BenchmarkSample` for a single labelled hand. Files with
    several hands produce several samples; empty label files are skipped. Sample order is
    deterministic (label files are sorted by name) so repeated benchmark runs are comparable.

    Args:
        dataset_root: dataset root containing ``images/`` and ``labels/``. Defaults to the
            repo-relative ``data/external/ultralytics_handkeypoints``.
        split: ``"val"`` (default) or ``"train"``.
        limit: optional cap on the number of *samples* (hands) yielded; ``None`` means no cap.
    """

    def __init__(
        self,
        dataset_root: Path | str = DEFAULT_DATASET_ROOT,
        split: str = DEFAULT_SPLIT,
        limit: int | None = None,
    ) -> None:
        self._root = Path(dataset_root)
        self._split = split
        self._limit = limit
        self._images_dir = self._root / "images" / split
        self._labels_dir = self._root / "labels" / split
        if not self._labels_dir.is_dir():
            raise FileNotFoundError(f"labels dir not found: {self._labels_dir}")
        if not self._images_dir.is_dir():
            raise FileNotFoundError(f"images dir not found: {self._images_dir}")
        self._label_paths: list[Path] = sorted(self._labels_dir.glob("*.txt"))

    def __len__(self) -> int:
        """Number of label *files* in the split (a lower bound on yielded samples; hands >= files).

        Counting hands would require parsing every file; the harness only needs an iterable, so the
        cheap file count (capped by ``limit``) is reported for progress bars.
        """
        file_count = len(self._label_paths)
        if self._limit is not None:
            return min(file_count, self._limit)
        return file_count

    def _image_path_for(self, label_path: Path) -> Path | None:
        """Resolve the image file matching a label file by stem, trying common extensions."""
        for suffix in (".jpg", ".jpeg", ".png"):
            candidate = self._images_dir / (label_path.stem + suffix)
            if candidate.is_file():
                return candidate
        return None

    @staticmethod
    def _parse_line(
        line: str,
        image_width: int,
        image_height: int,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Parse one YOLO-pose line into canonical-order pixel keypoints and visibility.

        Returns ``(uv_pixels [21, 2] float32, visibility [21] float32)`` in canonical MediaPipe
        order, or ``None`` if the line is blank / malformed (wrong field count).
        """
        fields = line.split()
        if len(fields) != _FIELDS_PER_LINE:
            return None
        values = np.asarray(fields, dtype=np.float32)
        keypoint_block = values[BOX_FIELD_COUNT:].reshape(NUM_KEYPOINTS, FIELDS_PER_KEYPOINT)

        uv_pixels = np.empty((NUM_KEYPOINTS, 2), dtype=np.float32)
        uv_pixels[:, COORD_X] = keypoint_block[:, COORD_X] * float(image_width)
        uv_pixels[:, COORD_Y] = keypoint_block[:, COORD_Y] * float(image_height)
        visibility = (keypoint_block[:, VIS_COL] > LABELLED_VISIBILITY).astype(np.float32)

        # Remap BOTH coordinates and visibility so a future non-identity permutation fixes them
        # together in the single place (CANON_FROM_ULTRALYTICS) with no adapter edits.
        uv_canonical = remap_to_canonical(uv_pixels, CANON_FROM_ULTRALYTICS)
        vis_canonical = remap_to_canonical(visibility, CANON_FROM_ULTRALYTICS)
        return uv_canonical, vis_canonical

    def samples(self) -> Iterator[BenchmarkSample]:
        """Yield one :class:`BenchmarkSample` per labelled hand, deterministic, honouring limit."""
        yielded = 0
        for label_path in self._label_paths:
            if self._limit is not None and yielded >= self._limit:
                return
            image_path = self._image_path_for(label_path)
            if image_path is None:
                continue
            text = label_path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                continue
            image_height, image_width = int(image_bgr.shape[0]), int(image_bgr.shape[1])

            for line in text.splitlines():
                if self._limit is not None and yielded >= self._limit:
                    return
                parsed = self._parse_line(line, image_width, image_height)
                if parsed is None:
                    continue
                uv_canonical, vis_canonical = parsed
                yield crop_and_normalize_gt(
                    image_bgr,
                    uv_canonical,
                    vis_canonical,
                    image_path=str(image_path),
                )
                yielded += 1

    def __iter__(self) -> Iterator[BenchmarkSample]:
        """Iterate samples (delegates to :meth:`samples`)."""
        return self.samples()


# --------------------------------------------------------------------------------------------- #
# Empirical proof: overlay gt keypoints on the crops and save a montage                          #
# --------------------------------------------------------------------------------------------- #
def _draw_overlay(sample: BenchmarkSample) -> np.ndarray:
    """Return a copy of ``sample.crop_bgr`` with gt keypoints + skeleton drawn on it.

    Ground-truth keypoints are crop-relative normalized ``[0, 1]``; multiply by ``CROP_SIZE`` to get
    pixel positions on the crop. Bones are drawn for edges whose both endpoints are visible.
    """
    canvas = sample.crop_bgr.copy()
    pixels = (sample.gt_keypoints * float(CROP_SIZE)).astype(np.int32)

    for parent_idx, child_idx in SKELETON_EDGES:
        if sample.visibility[parent_idx] > 0.0 and sample.visibility[child_idx] > 0.0:
            cv2.line(
                canvas,
                (int(pixels[parent_idx, 0]), int(pixels[parent_idx, 1])),
                (int(pixels[child_idx, 0]), int(pixels[child_idx, 1])),
                SKELETON_COLOR_BGR,
                SKELETON_THICKNESS_PX,
                lineType=cv2.LINE_AA,
            )
    for keypoint_idx in range(NUM_KEYPOINTS):
        if sample.visibility[keypoint_idx] > 0.0:
            cv2.circle(
                canvas,
                (int(pixels[keypoint_idx, 0]), int(pixels[keypoint_idx, 1])),
                KEYPOINT_RADIUS_PX,
                KEYPOINT_COLOR_BGR,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )
    return canvas


def _build_montage(tiles: list[np.ndarray], columns: int) -> np.ndarray:
    """Pack equally sized BGR tiles into a padded grid with ``columns`` columns."""
    num_rows = (len(tiles) + columns - 1) // columns
    cell = CROP_SIZE + MONTAGE_PAD_PX
    montage_height = num_rows * cell + MONTAGE_PAD_PX
    montage_width = columns * cell + MONTAGE_PAD_PX
    montage = np.full((montage_height, montage_width, 3), WHITE_BGR, dtype=np.uint8)
    for index, tile in enumerate(tiles):
        row = index // columns
        col = index % columns
        top = MONTAGE_PAD_PX + row * cell
        left = MONTAGE_PAD_PX + col * cell
        montage[top : top + CROP_SIZE, left : left + CROP_SIZE] = tile
    return montage


def main() -> None:
    """Load a few samples, assert gt is in ``[0, 1]``, and save the overlay montage PNG."""
    benchmark = UltralyticsHandBenchmark(split=DEFAULT_SPLIT, limit=DEFAULT_OVERLAY_SAMPLES)

    tiles: list[np.ndarray] = []
    for sample in benchmark.samples():
        assert sample.gt_keypoints.min() >= 0.0, "gt_keypoints below 0 — normalization broken"
        assert sample.gt_keypoints.max() <= 1.0, "gt_keypoints above 1 — normalization broken"
        assert sample.crop_bgr.shape == (CROP_SIZE, CROP_SIZE, 3), "unexpected crop shape"
        tiles.append(_draw_overlay(sample))

    if not tiles:
        raise RuntimeError("no samples produced — check dataset root / split")

    montage = _build_montage(tiles, MONTAGE_COLUMNS)
    DEFAULT_OVERLAY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(DEFAULT_OVERLAY_PATH), montage):
        raise RuntimeError(f"failed to write overlay to {DEFAULT_OVERLAY_PATH}")

    print(f"wrote {len(tiles)} overlaid crops to {DEFAULT_OVERLAY_PATH}")


if __name__ == "__main__":
    main()
