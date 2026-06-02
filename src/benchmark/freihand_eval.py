"""FreiHAND **evaluation** split adapter — the held-out bake-off benchmark.

This is distinct from :mod:`src.benchmark.freihand_dataset` (the *training* split, 32560 unique
poses x 4 augmented copies). The evaluation split ships its own ``evaluation_xyz.json`` /
``evaluation_K.json`` with one annotation per image and NO augmentation, so this adapter indexes
annotations straight (no ``% NUM_UNIQUE_SAMPLES`` wrap, no 4x assertion). It reuses the projection
(:func:`project_keypoints_to_pixels`), the canonical remap (:func:`remap_to_canonical` with
:data:`CANON_FROM_FREIHAND`), and the training crop convention (:func:`crop_and_normalize_gt`).

SANITY / leakage safety. FreiHAND historically *withholds* the official evaluation ground truth
(shipping placeholders), so this adapter does NOT trust ``evaluation_xyz.json`` blindly: at
construction it projects a few samples, checks the keypoints are non-degenerate and land inside the
crop (:func:`_eval_gt_is_valid`), and renders an overlay to ``validation/freihand_eval_check.png``.
If the eval GT looks invalid, it FALLS BACK to a leakage-safe held-out split of the *training* set
(the same unique-index ``"val"`` split used by ``src.data.external_hand_dataset``) so the bake-off
still scores on data the models never trained on. The chosen set is exposed as
:attr:`FreiHandEvalBenchmark.eval_set_used`.

This module is numpy + cv2 only (no torch). Run it directly to render the check overlay::

    python3 -m src.benchmark.freihand_eval
"""

from __future__ import annotations

import json
import logging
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
from src.benchmark.freihand_dataset import project_keypoints_to_pixels
from src.contracts import CROP_SIZE, NUM_KEYPOINTS, SKELETON_EDGES
from src.data.external_hand_dataset import (
    DEFAULT_EVAL_UNIQUE_FRACTION,
    DEFAULT_SEED,
    _unique_is_val,
)

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers per python-coding-standards.md)                              #
# --------------------------------------------------------------------------------------------- #
COORD_DIM_3D: int = 3  # FreiHAND joints are (x, y, z) meters
INTRINSICS_DIM: int = 3  # K is 3x3
NUM_IMAGE_CHANNELS: int = 3  # BGR
XYZ_ARRAY_RANK: int = 3  # evaluation_xyz is [N, 21, 3]
DEFAULT_DATA_ROOT: str = "data/external/freihand"
EVAL_RGB_SUBDIR: str = "evaluation/rgb"
EVAL_XYZ_FILENAME: str = "evaluation_xyz.json"
EVAL_K_FILENAME: str = "evaluation_K.json"
RGB_FILENAME_TEMPLATE: str = "%08d.jpg"

# Which set ended up being benchmarked (surfaced on the adapter and in logs).
EVAL_SET_OFFICIAL: str = "freihand_evaluation"  # the held-out evaluation split GT is valid
EVAL_SET_TRAIN_VAL: str = "freihand_train_val_holdout"  # fell back to a train-set val split

# GT-validity thresholds. A real hand fills a healthy fraction of its crop and is not collapsed to
# a point; placeholder/withheld GT is typically all-zero or a single repeated coordinate.
MIN_KEYPOINT_SPREAD: float = 0.05  # min normalized stddev of GT coords across the hand
MAX_KEYPOINT_SPREAD: float = 0.95  # guard against degenerate full-crop spread
IN_CROP_MARGIN: float = 1e-3  # GT must sit within [0, 1] (crop_and_normalize_gt clamps to this)
MIN_VALID_FRACTION: float = 0.75  # fraction of probed samples that must look like a real hand
NUM_VALIDITY_PROBES: int = 8  # samples projected to judge GT validity

# Check-overlay rendering.
DEFAULT_CHECK_COUNT: int = 4  # samples drawn into the eval-check overlay montage
_OVERLAY_KEYPOINT_RADIUS: int = 2
_OVERLAY_KEYPOINT_COLOR_BGR: tuple[int, int, int] = (0, 0, 255)  # red dots
_OVERLAY_EDGE_COLOR_BGR: tuple[int, int, int] = (0, 255, 0)  # green bones
_OVERLAY_EDGE_THICKNESS: int = 1
_OVERLAY_MONTAGE_COLS: int = 2
_CHECK_OUTPUT_PATH: Path = (
    Path(__file__).resolve().parents[2] / "validation" / "freihand_eval_check.png"
)


# --------------------------------------------------------------------------------------------- #
# GT-validity check (pure function so BOTH branches are unit-testable)                           #
# --------------------------------------------------------------------------------------------- #
def _eval_gt_is_valid(samples: list[BenchmarkSample]) -> bool:
    """Return ``True`` if the probed eval-set GT looks like real hands inside their crops.

    A sample passes when its crop-relative GT keypoints (a) span a sensible fraction of the crop
    (per-axis stddev in ``[MIN_KEYPOINT_SPREAD, MAX_KEYPOINT_SPREAD]`` — not collapsed to a point,
    not pathologically spread) and (b) all sit within the ``[0, 1]`` crop box. The set is valid when
    at least :data:`MIN_VALID_FRACTION` of the probed samples pass; placeholder GT (all-zero or one
    repeated coordinate) fails the spread test and trips the fallback.
    """
    if not samples:
        return False
    passed = sum(1 for sample in samples if _sample_gt_looks_like_hand(sample))
    return passed >= math.ceil(MIN_VALID_FRACTION * len(samples))


def _sample_gt_looks_like_hand(sample: BenchmarkSample) -> bool:
    """True if one sample's GT keypoints are non-degenerate and inside the crop box."""
    gt = np.asarray(sample.gt_keypoints, dtype=np.float64)
    inside = bool(
        np.all(gt >= -IN_CROP_MARGIN) and np.all(gt <= 1.0 + IN_CROP_MARGIN)
    )
    spread = float(np.std(gt, axis=0).min())  # the tighter of the two axes
    non_degenerate = MIN_KEYPOINT_SPREAD <= spread <= MAX_KEYPOINT_SPREAD
    return inside and non_degenerate


# --------------------------------------------------------------------------------------------- #
# Held-out eval benchmark                                                                        #
# --------------------------------------------------------------------------------------------- #
class FreiHandEvalBenchmark:
    """Iterable adapter over the held-out FreiHAND set, yielding :class:`BenchmarkSample`s.

    On construction it loads the evaluation annotations, probes a few samples, and decides which
    set to expose: the official evaluation split when its GT is valid, otherwise a leakage-safe
    held-out ``"val"`` split of the training set. Supports ``len()``, integer indexing, iteration,
    and a :meth:`samples` generator.

    Args:
        data_root: path to the ``freihand`` directory.
        limit: optional cap on the number of exposed samples.
        seed: seed for the training-set val split used by the fallback.
        eval_unique_fraction: share of unique training poses held out in the fallback.

    Attributes:
        eval_set_used: :data:`EVAL_SET_OFFICIAL` or :data:`EVAL_SET_TRAIN_VAL`.
    """

    def __init__(
        self,
        data_root: str | Path = DEFAULT_DATA_ROOT,
        limit: int | None = None,
        seed: int = DEFAULT_SEED,
        eval_unique_fraction: float = DEFAULT_EVAL_UNIQUE_FRACTION,
    ) -> None:
        self._data_root = Path(data_root)
        self._seed = seed
        self._eval_unique_fraction = eval_unique_fraction
        self._rgb_dir = self._data_root / EVAL_RGB_SUBDIR

        self._xyz = self._load_annotation(self._data_root / EVAL_XYZ_FILENAME)
        self._intrinsics = self._load_annotation(self._data_root / EVAL_K_FILENAME)
        self._validate_annotation_shapes()

        available = self._count_available_images()
        self._eval_length = available if limit is None else min(limit, available)

        # Decide which set to expose, then build the index list for it.
        self.eval_set_used = self._choose_eval_set()
        self._image_indices = self._build_index_list(limit)
        logger.info(
            "FreiHandEvalBenchmark using %s split (%d samples)",
            self.eval_set_used,
            len(self._image_indices),
        )

    # -- loading / validation ------------------------------------------------------------------ #
    @staticmethod
    def _load_annotation(json_path: Path) -> np.ndarray:
        """Load one FreiHAND annotation JSON list into a float64 numpy array."""
        if not json_path.is_file():
            raise FileNotFoundError(f"missing FreiHAND eval annotation: {json_path}")
        with json_path.open("r", encoding="utf-8") as handle:
            return np.asarray(json.load(handle), dtype=np.float64)

    def _validate_annotation_shapes(self) -> None:
        """Fail fast on malformed eval annotations (wrong joint / intrinsics rank)."""
        if self._xyz.ndim != XYZ_ARRAY_RANK or self._xyz.shape[1:] != (
            NUM_KEYPOINTS,
            COORD_DIM_3D,
        ):
            raise ValueError(
                f"evaluation_xyz must be [N, {NUM_KEYPOINTS}, {COORD_DIM_3D}]; "
                f"got {self._xyz.shape!r}"
            )
        if self._intrinsics.shape[1:] != (INTRINSICS_DIM, INTRINSICS_DIM):
            raise ValueError(
                f"evaluation_K must be [N, {INTRINSICS_DIM}, {INTRINSICS_DIM}]; "
                f"got {self._intrinsics.shape!r}"
            )
        if len(self._xyz) != len(self._intrinsics):
            raise ValueError(
                f"evaluation_xyz / evaluation_K count mismatch: "
                f"{len(self._xyz)} vs {len(self._intrinsics)}"
            )

    def _count_available_images(self) -> int:
        """Count the eval RGB images present on disk."""
        if not self._rgb_dir.is_dir():
            raise FileNotFoundError(f"missing FreiHAND eval rgb dir: {self._rgb_dir}")
        return sum(1 for _ in self._rgb_dir.glob("*.jpg"))

    # -- eval-set selection -------------------------------------------------------------------- #
    def _choose_eval_set(self) -> str:
        """Probe the official eval GT and return which set to benchmark on.

        Withheld FreiHAND eval GT is typically all-zero (or non-finite); projecting that yields
        ``nan`` pixels and would crash :func:`crop_and_normalize_gt` (``round(nan)``), so this is
        caught up front BEFORE probing rather than relying on the per-sample validity check.
        """
        if np.allclose(self._xyz, 0.0) or not bool(np.isfinite(self._xyz).all()):
            logger.warning(
                "FreiHAND evaluation GT is all-zero / non-finite (withheld); falling back to a "
                "leakage-safe held-out val split of the TRAINING set"
            )
            return EVAL_SET_TRAIN_VAL
        probe_count = min(NUM_VALIDITY_PROBES, self._eval_length)
        probes = [self._build_eval_sample(index) for index in range(probe_count)]
        if _eval_gt_is_valid(probes):
            return EVAL_SET_OFFICIAL
        logger.warning(
            "FreiHAND evaluation GT looks invalid/withheld; falling back to a leakage-safe "
            "held-out val split of the TRAINING set"
        )
        return EVAL_SET_TRAIN_VAL

    def _build_index_list(self, limit: int | None) -> list[int]:
        """Index list for the chosen set (straight eval indices, or train-set val uniques)."""
        if self.eval_set_used == EVAL_SET_OFFICIAL:
            return list(range(self._eval_length))
        # Fallback: leakage-safe held-out uniques from the training set. One representative image
        # per held-out unique (image_index == unique_index) so the val poses are never augmented
        # copies of training poses.
        from src.benchmark.freihand_dataset import (  # local: avoid train-adapter import cost
            NUM_UNIQUE_SAMPLES,
            FreiHandBenchmark,
        )

        self._train_benchmark = FreiHandBenchmark(self._data_root, limit=None)
        train_available = len(self._train_benchmark)
        val_indices = [
            unique_index
            for unique_index in range(NUM_UNIQUE_SAMPLES)
            if unique_index < train_available
            and _unique_is_val(unique_index, self._seed, self._eval_unique_fraction)
        ]
        if limit is not None:
            val_indices = val_indices[:limit]
        return val_indices

    # -- sample construction ------------------------------------------------------------------- #
    def _eval_image_path(self, image_index: int) -> Path:
        """Path to one evaluation RGB image."""
        return self._rgb_dir / (RGB_FILENAME_TEMPLATE % image_index)

    def _build_eval_sample(self, image_index: int) -> BenchmarkSample:
        """Build a :class:`BenchmarkSample` from one EVALUATION image (1:1 annotation, no wrap)."""
        image_path = self._eval_image_path(image_index)
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"cv2 could not read eval image: {image_path}")

        uv_native = project_keypoints_to_pixels(
            self._xyz[image_index], self._intrinsics[image_index]
        )
        uv_canonical = remap_to_canonical(uv_native, CANON_FROM_FREIHAND)
        visibility = np.ones(NUM_KEYPOINTS, dtype=np.float32)
        return crop_and_normalize_gt(
            image_bgr=image_bgr,
            keypoints_uv=uv_canonical,
            visibility=visibility,
            image_path=str(image_path),
        )

    def __len__(self) -> int:
        return len(self._image_indices)

    def __getitem__(self, index: int) -> BenchmarkSample:
        """Build the :class:`BenchmarkSample` for the ``index``-th exposed sample."""
        if index < 0:
            index += len(self._image_indices)
        if not 0 <= index < len(self._image_indices):
            raise IndexError(f"index {index} out of range [0, {len(self._image_indices)})")
        image_index = self._image_indices[index]
        if self.eval_set_used == EVAL_SET_OFFICIAL:
            return self._build_eval_sample(image_index)
        return self._train_benchmark[image_index]

    def samples(self) -> Iterator[BenchmarkSample]:
        """Yield every exposed :class:`BenchmarkSample` in index order."""
        for index in range(len(self._image_indices)):
            yield self[index]

    def __iter__(self) -> Iterator[BenchmarkSample]:
        return self.samples()

    # -- check overlay ------------------------------------------------------------------------- #
    def render_check_overlay(
        self,
        output_path: Path = _CHECK_OUTPUT_PATH,
        count: int = DEFAULT_CHECK_COUNT,
    ) -> Path:
        """Render an overlay of the first ``count`` exposed samples and assert non-degeneracy.

        Raises:
            RuntimeError: if even the chosen set's GT is degenerate (so neither the official eval
                GT nor the fallback produced usable hands).
        """
        num = min(count, len(self._image_indices))
        chosen = [self[index] for index in range(num)]
        if not _eval_gt_is_valid(chosen):
            raise RuntimeError(
                f"chosen eval set '{self.eval_set_used}' has degenerate GT after fallback"
            )
        montage = _build_montage([_draw_overlay(sample) for sample in chosen])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), montage):
            raise RuntimeError(f"failed to write eval-check overlay to {output_path}")
        logger.info("wrote eval-check overlay (%s) to %s", self.eval_set_used, output_path)
        return output_path


# --------------------------------------------------------------------------------------------- #
# Overlay helpers                                                                                #
# --------------------------------------------------------------------------------------------- #
def _draw_overlay(sample: BenchmarkSample) -> np.ndarray:
    """Draw the GT skeleton (green) + keypoints (red) onto a copy of the crop."""
    canvas: np.ndarray = np.ascontiguousarray(sample.crop_bgr.copy(), dtype=np.uint8)
    pixels = (sample.gt_keypoints * float(CROP_SIZE)).astype(np.int32)
    for parent_idx, child_idx in SKELETON_EDGES:
        parent = (int(pixels[parent_idx, 0]), int(pixels[parent_idx, 1]))
        child = (int(pixels[child_idx, 0]), int(pixels[child_idx, 1]))
        cv2.line(canvas, parent, child, _OVERLAY_EDGE_COLOR_BGR, _OVERLAY_EDGE_THICKNESS)
    for keypoint_idx in range(NUM_KEYPOINTS):
        center = (int(pixels[keypoint_idx, 0]), int(pixels[keypoint_idx, 1]))
        cv2.circle(canvas, center, _OVERLAY_KEYPOINT_RADIUS, _OVERLAY_KEYPOINT_COLOR_BGR, -1)
    return canvas


def _build_montage(crops: list[np.ndarray]) -> np.ndarray:
    """Tile equally-sized crops into a row-major montage, padding the final row with black."""
    if not crops:
        raise ValueError("cannot build a montage from zero crops")
    num_cols = _OVERLAY_MONTAGE_COLS
    num_rows = math.ceil(len(crops) / num_cols)
    blank = np.zeros((CROP_SIZE, CROP_SIZE, NUM_IMAGE_CHANNELS), dtype=np.uint8)
    padded = crops + [blank] * (num_rows * num_cols - len(crops))
    rows = [np.hstack(padded[row * num_cols : (row + 1) * num_cols]) for row in range(num_rows)]
    return np.vstack(rows)


def main() -> None:
    """Build the held-out eval benchmark, render the check overlay, and report the set used."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    benchmark = FreiHandEvalBenchmark(limit=DEFAULT_CHECK_COUNT)
    output = benchmark.render_check_overlay()
    logger.info(
        "eval set: %s | exposed: %d | overlay: %s",
        benchmark.eval_set_used,
        len(benchmark),
        output,
    )


if __name__ == "__main__":
    main()
