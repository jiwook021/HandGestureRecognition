"""FreiHAND benchmark adapter — loads the public FreiHAND dataset as :class:`BenchmarkSample`s.

FreiHAND ships 3D joint annotations (meters) plus per-image camera intrinsics; this adapter
projects them to 2D pixel keypoints with the pinhole model, remaps to the canonical MediaPipe
joint order, and reuses the training crop convention via
:func:`src.benchmark.contracts.crop_and_normalize_gt`. The result feeds the benchmark harness so
the HOT3D pose models are evaluated on the exact crop distribution they were trained on.

Layout discovered under the data root (verified against the downloaded files)::

    freihand/
        training_xyz.json      # list[N][21][3]  3D joints xyz, meters, MediaPipe order
        training_K.json        # list[N][3][3]   camera intrinsics K
        training/rgb/%08d.jpg  # 224x224 BGR images; 130240 = 32560 * 4 augmented copies

The first 32560 images are the green-screen originals; the remaining three quarters are augmented
copies (background composited) that REUSE the same ``xyz``/``K`` annotation, indexed by
``image_index % NUM_UNIQUE_SAMPLES``.

Projection (pinhole): ``uvw = K @ xyz^T`` then ``u = uvw[0] / uvw[2]``, ``v = uvw[1] / uvw[2]``.

This module is numpy + cv2 only (no torch). Run it directly to render the empirical proof overlay::

    python3 -m src.benchmark.freihand_dataset
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from src.benchmark.contracts import (
    CANON_FROM_FREIHAND,
    BenchmarkSample,
    crop_and_normalize_gt,
    remap_to_canonical,
)
from src.contracts import CROP_SIZE, NUM_KEYPOINTS, SKELETON_EDGES

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers per python-coding-standards.md)                              #
# --------------------------------------------------------------------------------------------- #
NUM_UNIQUE_SAMPLES: int = 32560  # green-screen originals; the 130240 image set is 4x this
COORD_DIM_3D: int = 3  # FreiHAND joints are (x, y, z) in meters
COORD_DIM_2D: int = 2  # projected pixel keypoints are (u, v)
INTRINSICS_DIM: int = 3  # K is a 3x3 matrix
HOMOGENEOUS_W_INDEX: int = 2  # projective depth row of K @ xyz
DEFAULT_PREVIEW_COUNT: int = 6  # samples drawn into the validation overlay montage
MIN_CROP_STD: float = 1.0  # a real (non-blank) crop must vary at least this much in uint8 units
RGB_FILENAME_TEMPLATE: str = "%08d.jpg"  # FreiHAND zero-padded image name
TRAIN_SPLIT: str = "train"  # only split with public 3D joint annotations we project from
DEFAULT_SPLIT: str = TRAIN_SPLIT

# Per-split on-disk names. FreiHAND prefixes its annotation JSONs and rgb subdir by split; only the
# training split publishes the xyz joints this adapter projects, so it is the supported default.
_SPLIT_RGB_SUBDIR: dict[str, str] = {TRAIN_SPLIT: "training/rgb"}
_SPLIT_XYZ_FILENAME: dict[str, str] = {TRAIN_SPLIT: "training_xyz.json"}
_SPLIT_K_FILENAME: dict[str, str] = {TRAIN_SPLIT: "training_K.json"}

# Overlay-drawing constants.
_OVERLAY_KEYPOINT_RADIUS: int = 2
_OVERLAY_KEYPOINT_COLOR_BGR: tuple[int, int, int] = (0, 0, 255)  # red dots
_OVERLAY_EDGE_COLOR_BGR: tuple[int, int, int] = (0, 255, 0)  # green bones
_OVERLAY_EDGE_THICKNESS: int = 1
_OVERLAY_MONTAGE_COLS: int = 3
_OVERLAY_OUTPUT_PATH: Path = (
    Path(__file__).resolve().parents[2] / "validation" / "freihand_overlay.png"
)


def project_keypoints_to_pixels(xyz_meters: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """Project ``[NUM_KEYPOINTS, 3]`` metric 3D joints to ``[NUM_KEYPOINTS, 2]`` pixel ``(u, v)``.

    Pinhole model: ``uvw = K @ xyz^T``; ``u = uvw[0] / uvw[2]``, ``v = uvw[1] / uvw[2]``.

    Args:
        xyz_meters: ``[NUM_KEYPOINTS, 3]`` 3D joints in camera coordinates (meters).
        intrinsics: ``[3, 3]`` camera intrinsic matrix ``K``.

    Returns:
        ``[NUM_KEYPOINTS, 2]`` float32 pixel coordinates in the FULL image.

    Raises:
        ValueError: on a malformed joint array or intrinsics shape.
    """
    xyz_meters = np.asarray(xyz_meters, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if xyz_meters.shape != (NUM_KEYPOINTS, COORD_DIM_3D):
        raise ValueError(
            f"xyz_meters must be [{NUM_KEYPOINTS}, {COORD_DIM_3D}], got {xyz_meters.shape!r}"
        )
    if intrinsics.shape != (INTRINSICS_DIM, INTRINSICS_DIM):
        raise ValueError(
            f"intrinsics must be [{INTRINSICS_DIM}, {INTRINSICS_DIM}], got {intrinsics.shape!r}"
        )

    uvw = intrinsics @ xyz_meters.T  # [3, NUM_KEYPOINTS]
    depth = uvw[HOMOGENEOUS_W_INDEX, :]
    uv = (uvw[:HOMOGENEOUS_W_INDEX, :] / depth).T  # [NUM_KEYPOINTS, 2]
    return np.ascontiguousarray(uv, dtype=np.float32)


class FreiHandBenchmark:
    """Iterable adapter over the FreiHAND training split, yielding :class:`BenchmarkSample`s.

    Annotations are loaded once into memory (two small JSON files); images are read lazily per
    sample. Supports ``len()`` and integer indexing, and a :meth:`samples` generator.

    Args:
        data_root: path to the ``freihand`` directory holding ``training_*.json`` and ``training/``.
        split: dataset split to load; only :data:`TRAIN_SPLIT` ships the 3D joints we project from.
        limit: optional cap on the number of samples to expose (clamped to the image count).
        canon_from_freihand: joint-order permutation into the canonical layout; defaults to the
            shared :data:`CANON_FROM_FREIHAND` (verify via the overlay before changing).
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = DEFAULT_SPLIT,
        limit: int | None = None,
        canon_from_freihand: tuple[int, ...] = CANON_FROM_FREIHAND,
    ) -> None:
        if split not in _SPLIT_XYZ_FILENAME:
            supported = ", ".join(sorted(_SPLIT_XYZ_FILENAME))
            raise ValueError(f"unsupported split {split!r}; supported: {supported}")

        self._data_root = Path(data_root)
        self._split = split
        self._rgb_dir = self._data_root / _SPLIT_RGB_SUBDIR[split]
        self._canon_from_freihand = canon_from_freihand

        self._xyz = self._load_annotation(self._data_root / _SPLIT_XYZ_FILENAME[split])
        self._intrinsics = self._load_annotation(self._data_root / _SPLIT_K_FILENAME[split])
        if len(self._xyz) != NUM_UNIQUE_SAMPLES:
            raise ValueError(
                f"expected {NUM_UNIQUE_SAMPLES} xyz annotations, got {len(self._xyz)}"
            )
        if len(self._intrinsics) != NUM_UNIQUE_SAMPLES:
            raise ValueError(
                f"expected {NUM_UNIQUE_SAMPLES} K annotations, got {len(self._intrinsics)}"
            )

        available_images = self._count_available_images()
        self._length = available_images if limit is None else min(limit, available_images)

    @staticmethod
    def _load_annotation(json_path: Path) -> np.ndarray:
        """Load one FreiHAND annotation JSON list into a float64 numpy array."""
        if not json_path.is_file():
            raise FileNotFoundError(f"missing FreiHAND annotation: {json_path}")
        with json_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return np.asarray(data, dtype=np.float64)

    def _count_available_images(self) -> int:
        """Count how many of the (possibly augmented) RGB images actually exist on disk."""
        if not self._rgb_dir.is_dir():
            raise FileNotFoundError(f"missing FreiHAND rgb dir: {self._rgb_dir}")
        return sum(1 for _ in self._rgb_dir.glob("*.jpg"))

    def _image_path(self, image_index: int) -> Path:
        """Absolute path to the RGB image for a given global image index."""
        return self._rgb_dir / (RGB_FILENAME_TEMPLATE % image_index)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, image_index: int) -> BenchmarkSample:
        """Build the :class:`BenchmarkSample` for one global image index.

        The annotation index wraps with ``% NUM_UNIQUE_SAMPLES`` because the augmented image copies
        reuse the original green-screen annotations.
        """
        if image_index < 0:
            image_index += self._length
        if not 0 <= image_index < self._length:
            raise IndexError(f"index {image_index} out of range [0, {self._length})")

        annotation_index = image_index % NUM_UNIQUE_SAMPLES
        image_path = self._image_path(image_index)
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"cv2 could not read image: {image_path}")

        uv_native = project_keypoints_to_pixels(
            self._xyz[annotation_index], self._intrinsics[annotation_index]
        )
        uv_canonical = remap_to_canonical(uv_native, self._canon_from_freihand)
        visibility = np.ones(NUM_KEYPOINTS, dtype=np.float32)

        return crop_and_normalize_gt(
            image_bgr=image_bgr,
            keypoints_uv=uv_canonical,
            visibility=visibility,
            image_path=str(image_path),
        )

    def samples(self) -> Iterator[BenchmarkSample]:
        """Yield every exposed :class:`BenchmarkSample` in image-index order."""
        for image_index in range(self._length):
            yield self[image_index]

    def __iter__(self) -> Iterator[BenchmarkSample]:
        return self.samples()


# --------------------------------------------------------------------------------------------- #
# Empirical-proof overlay (run via ``python3 -m src.benchmark.freihand_dataset``)                #
# --------------------------------------------------------------------------------------------- #
def _draw_overlay(sample: BenchmarkSample) -> np.ndarray:
    """Draw the gt skeleton + keypoints (denormalized by CROP_SIZE) onto a copy of the crop."""
    canvas = sample.crop_bgr.copy()
    pixels = (sample.gt_keypoints * float(CROP_SIZE)).astype(np.int32)

    for parent_idx, child_idx in SKELETON_EDGES:
        parent = (int(pixels[parent_idx, 0]), int(pixels[parent_idx, 1]))
        child = (int(pixels[child_idx, 0]), int(pixels[child_idx, 1]))
        cv2.line(canvas, parent, child, _OVERLAY_EDGE_COLOR_BGR, _OVERLAY_EDGE_THICKNESS)
    for keypoint_idx in range(NUM_KEYPOINTS):
        center = (int(pixels[keypoint_idx, 0]), int(pixels[keypoint_idx, 1]))
        cv2.circle(canvas, center, _OVERLAY_KEYPOINT_RADIUS, _OVERLAY_KEYPOINT_COLOR_BGR, -1)
    return canvas


def _build_montage(crops: list[np.ndarray], num_cols: int) -> np.ndarray:
    """Tile equally-sized crops into a row-major montage, padding the final row with black."""
    num_rows = math.ceil(len(crops) / num_cols)
    blank = np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
    padded = crops + [blank] * (num_rows * num_cols - len(crops))
    rows = [
        np.hstack(padded[row * num_cols : (row + 1) * num_cols]) for row in range(num_rows)
    ]
    return np.vstack(rows)


def main() -> None:
    """Render the FreiHAND projection/remap proof overlay and assert the contract invariants."""
    data_root = Path(__file__).resolve().parents[2] / "data" / "external" / "freihand"
    benchmark = FreiHandBenchmark(data_root, limit=DEFAULT_PREVIEW_COUNT)
    print(f"FreiHAND benchmark exposes {len(benchmark)} samples from {data_root}")

    overlays: list[np.ndarray] = []
    for image_index, sample in enumerate(benchmark.samples()):
        gt = sample.gt_keypoints
        if not (float(gt.min()) >= 0.0 and float(gt.max()) <= 1.0):
            raise AssertionError(
                f"gt_keypoints out of [0, 1] for sample {image_index}: "
                f"[{float(gt.min())}, {float(gt.max())}]"
            )
        crop_std = float(sample.crop_bgr.std())
        if crop_std <= MIN_CROP_STD:
            raise AssertionError(
                f"crop for sample {image_index} is near-blank (std={crop_std:.3f})"
            )
        print(
            f"  sample {image_index}: gt in [{float(gt.min()):.3f}, {float(gt.max()):.3f}], "
            f"crop std={crop_std:.1f}, path={Path(sample.image_path).name}"
        )
        overlays.append(_draw_overlay(sample))

    montage = _build_montage(overlays, _OVERLAY_MONTAGE_COLS)
    _OVERLAY_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(_OVERLAY_OUTPUT_PATH), montage):
        raise RuntimeError(f"failed to write overlay to {_OVERLAY_OUTPUT_PATH}")
    print(f"wrote overlay montage to {_OVERLAY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
