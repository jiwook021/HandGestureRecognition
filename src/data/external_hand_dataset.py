"""External human-hand TRAINING datasets (FreiHAND / Ultralytics) for the pose CNN.

The benchmark adapters in :mod:`src.benchmark.freihand_dataset` and
:mod:`src.benchmark.ultralytics_dataset` produce :class:`~src.benchmark.contracts.BenchmarkSample`
objects (``crop_bgr`` uint8 BGR, ``gt_keypoints`` ``[21, 2]`` normalized, ``visibility`` ``[21]``).
This module wraps those *eval* adapters as map-style :class:`torch.utils.data.Dataset`\\ s that emit
the EXACT HOT3D training-sample schema (see :mod:`src.data.hot3d_dataset`):

    {
        "crop":       torch.float32 [RGB_CHANNELS, CROP_SIZE, CROP_SIZE] in [0, 1], RGB, CHW,
        "keypoints":  torch.float32 [NUM_KEYPOINTS, coord_dim]          in [0, 1],
        "visibility": torch.float32 [NUM_KEYPOINTS],
    }

so the real human-hand data can be ``ConcatDataset``-ed with the HOT3D cache and fed to the same
training loop.

Critical correctness decisions (documented inline at the relevant sites):

* **Channel order.** ``BenchmarkSample.crop_bgr`` is cv2 BGR; the HOT3D training cache is RGB. Every
  crop is converted BGR -> RGB before becoming a tensor.
* **Handedness.** The deployed model only ever sees RIGHT hands at inference, so we NEVER random
  flip. FreiHAND ships 3D joints, so each sample's chirality is computed from the scalar triple
  product of ``(index_mcp - wrist, pinky_mcp - wrist, thumb_tip - wrist)``. The sign convention was
  VERIFIED by rendering marked crops (positive = right ~93%, negative = left ~7%); confident LEFT
  hands are canonicalized to right by mirroring (``x -> 1 - x`` plus a horizontal crop flip), while
  near-edge-on poses inside a noise deadzone keep their original chirality. The Ultralytics dataset
  is 2D-only (chirality ambiguous) and is used as-is by default, behind a flag.
* **FreiHAND leakage.** 130240 images = 32560 unique poses x 4 augmented copies sharing one
  annotation. The train/val split is decided over the UNIQUE index (``image_index % 32560``) with a
  STABLE ``hashlib`` hash (never Python's per-process-salted ``hash()``), so all copies of one pose
  land on the same side and ``"train"`` / ``"val"`` unique sets are provably disjoint.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from src.benchmark.contracts import BenchmarkSample
from src.benchmark.freihand_dataset import (
    NUM_UNIQUE_SAMPLES,
    FreiHandBenchmark,
)
from src.benchmark.ultralytics_dataset import UltralyticsHandBenchmark
from src.data.cache_dataset import CachedHot3dDataset
from src.data.hot3d_dataset import (
    SAMPLE_KEY_CROP,
    SAMPLE_KEY_KEYPOINTS,
    SAMPLE_KEY_VISIBILITY,
)
from src.models.base import COORD_DIM_2D, COORD_DIM_3D

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers per python-coding-standards.md)                              #
# --------------------------------------------------------------------------------------------- #
PIXEL_MAX: float = 255.0  # 8-bit normalization divisor
NORM_MIN: float = 0.0  # lower bound of normalized coordinates
NORM_MAX: float = 1.0  # upper bound of normalized coordinates
MIRROR_ORIGIN: float = 1.0  # x -> MIRROR_ORIGIN - x mirrors a [0, 1] coordinate
HASH_BUCKETS: int = 10_000  # resolution of the stable train/val hash bucketing
DEFAULT_EVAL_UNIQUE_FRACTION: float = 0.15  # share of unique FreiHAND poses held out for val
DEFAULT_SEED: int = 0
HW_AXIS_WIDTH: int = 1  # numpy image axis for width (H, W, C)

SOURCE_FREIHAND: str = "freihand"
SOURCE_ULTRALYTICS: str = "ultralytics"
SUPPORTED_SOURCES: frozenset[str] = frozenset({SOURCE_FREIHAND, SOURCE_ULTRALYTICS})

SPLIT_TRAIN: str = "train"
SPLIT_VAL: str = "val"
SUPPORTED_SPLITS: frozenset[str] = frozenset({SPLIT_TRAIN, SPLIT_VAL})

# Canonical (MediaPipe) keypoint indices used for the FreiHAND chirality test. FreiHAND ships joints
# in canonical order, so these indices apply directly to its native xyz array.
WRIST_INDEX: int = 0
INDEX_MCP_INDEX: int = 5
PINKY_MCP_INDEX: int = 17
THUMB_TIP_INDEX: int = 4

# Chirality convention, VERIFIED by rendering positive- and negative-sign FreiHAND crops with the
# thumb/index-mcp/pinky-mcp/wrist joints marked and visually confirming the hand: a POSITIVE scalar
# triple product is a RIGHT hand (~93% of poses), a NEGATIVE product is a LEFT hand (~7%). LEFT
# hands are mirrored to right; right hands are left untouched.
RIGHT_HAND_TRIPLE_SIGN: float = 1.0

# Near-edge-on poses give a triple product whose magnitude is dominated by annotation noise, so the
# sign is unreliable there (the bottom ~1.3% of |triple| on both signs cluster below this band).
# Such degenerate poses are visually near chirality-neutral, so they are left AS-IS rather than
# mirrored on a noisy sign — this avoids flipping a noise-negative true right hand to a false left.
CHIRALITY_DEADZONE: float = 1e-5


def _benchmark_sample_to_training_dict(
    sample: BenchmarkSample,
    *,
    mirror: bool,
    coord_dim: int,
) -> dict[str, torch.Tensor]:
    """Convert one :class:`BenchmarkSample` into the HOT3D training-sample dict.

    Steps: BGR -> RGB, optional horizontal mirror (left-hand canonicalization), HWC uint8 ->
    CHW float ``[0, 1]`` tensor, and keypoint/visibility tensors with the matching mirror applied.

    Args:
        sample: source benchmark sample (``crop_bgr`` uint8 BGR, ``gt_keypoints`` ``[21, 2]``).
        mirror: if ``True``, horizontally flip the crop and mirror keypoint x (``x -> 1 - x``) to
            turn a LEFT hand into a RIGHT one.
        coord_dim: target coordinate dimension; only 2D is supported for real-hand datasets.

    Returns:
        ``{crop, keypoints, visibility}`` matching the HOT3D schema.

    Raises:
        ValueError: if ``coord_dim`` is not 2.
    """
    if coord_dim != COORD_DIM_2D:
        raise ValueError(
            f"real-hand datasets only support coord_dim={COORD_DIM_2D} (2D); got {coord_dim}. "
            "The 3D z convention cannot be matched to the HOT3D cache, so 3D is refused."
        )

    crop_bgr = sample.crop_bgr
    crop_rgb = np.ascontiguousarray(crop_bgr[:, :, ::-1])  # BGR -> RGB
    keypoints_xy = np.asarray(sample.gt_keypoints, dtype=np.float32).copy()

    if mirror:
        crop_rgb = np.ascontiguousarray(np.flip(crop_rgb, axis=HW_AXIS_WIDTH))
        keypoints_xy[:, 0] = MIRROR_ORIGIN - keypoints_xy[:, 0]

    crop_chw = torch.from_numpy(crop_rgb).permute(2, 0, 1).float() / PIXEL_MAX
    keypoints = torch.from_numpy(np.ascontiguousarray(keypoints_xy))
    visibility = torch.from_numpy(np.asarray(sample.visibility, dtype=np.float32).copy())
    return {
        SAMPLE_KEY_CROP: crop_chw,
        SAMPLE_KEY_KEYPOINTS: keypoints,
        SAMPLE_KEY_VISIBILITY: visibility,
    }


def _stable_unique_bucket(unique_index: int, seed: int) -> float:
    """Return a deterministic value in ``[0, 1)`` for a FreiHAND unique-pose index.

    Uses SHA-256 (NOT Python's per-process-salted ``hash()``) so the same unique index always lands
    in the same bucket across processes and runs, which is what makes the leakage-safe split stable.
    """
    digest = hashlib.sha256(f"{seed}:{unique_index}".encode()).hexdigest()
    return (int(digest, 16) % HASH_BUCKETS) / float(HASH_BUCKETS)


def _unique_is_val(unique_index: int, seed: int, eval_unique_fraction: float) -> bool:
    """True if a FreiHAND unique-pose index belongs to the held-out validation split."""
    return _stable_unique_bucket(unique_index, seed) < eval_unique_fraction


def _freihand_triple_products(benchmark: FreiHandBenchmark) -> np.ndarray:
    """Compute the per-unique chirality scalar triple product for every FreiHAND pose.

    Reads the benchmark's loaded 3D joints (``_xyz``) directly — the public adapter exposes no xyz
    accessor, so this is the intended reuse path. The scalar triple product of
    ``(index_mcp - wrist, pinky_mcp - wrist, thumb_tip - wrist)`` encodes the hand chirality: its
    SIGN is the handedness (positive = right) and its MAGNITUDE is the confidence (near-zero =
    degenerate edge-on pose).

    Returns:
        ``[NUM_UNIQUE_SAMPLES]`` float64 array of the signed triple product per unique pose.
    """
    xyz = np.asarray(benchmark._xyz, dtype=np.float64)  # [NUM_UNIQUE_SAMPLES, 21, 3]
    wrist = xyz[:, WRIST_INDEX]
    edge_index = xyz[:, INDEX_MCP_INDEX] - wrist
    edge_pinky = xyz[:, PINKY_MCP_INDEX] - wrist
    edge_thumb = xyz[:, THUMB_TIP_INDEX] - wrist
    return np.einsum("ij,ij->i", np.cross(edge_index, edge_pinky), edge_thumb)


class FreiHandTrainDataset(Dataset[dict[str, torch.Tensor]]):
    """Map-style FreiHAND training dataset of canonicalized RIGHT hands.

    Wraps :class:`FreiHandBenchmark`, restricts the exposed images to one leakage-safe split,
    mirrors detected LEFT hands to right, and emits the HOT3D training schema.

    Args:
        data_root: path to the ``freihand`` directory.
        split: ``"train"`` (complement) or ``"val"`` (held-out uniques). For ``"val"`` exactly one
            representative image per held-out unique is exposed (``image_index == unique_index``) to
            avoid 4x redundant validation; ``"train"`` exposes every available image whose unique is
            in the training set.
        eval_unique_fraction: share of unique poses held out for validation.
        coord_dim: target coordinate dim (only 2 supported).
        seed: seed for the stable split hash.
        canonicalize_handedness: if ``True`` (default), mirror LEFT hands to right.
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = SPLIT_TRAIN,
        *,
        eval_unique_fraction: float = DEFAULT_EVAL_UNIQUE_FRACTION,
        coord_dim: int = COORD_DIM_2D,
        seed: int = DEFAULT_SEED,
        canonicalize_handedness: bool = True,
    ) -> None:
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"split must be one of {sorted(SUPPORTED_SPLITS)}; got {split!r}")
        if coord_dim not in (COORD_DIM_2D, COORD_DIM_3D):
            raise ValueError(f"coord_dim must be 2 or 3; got {coord_dim}")

        self._benchmark = FreiHandBenchmark(data_root, limit=None)
        self._coord_dim = coord_dim
        self._canonicalize = canonicalize_handedness
        self._triple_products = _freihand_triple_products(self._benchmark)
        self._image_indices = self._select_image_indices(split, seed, eval_unique_fraction)

    def _select_image_indices(
        self, split: str, seed: int, eval_unique_fraction: float
    ) -> list[int]:
        """Build the list of source image indices belonging to this leakage-safe split."""
        available_images = len(self._benchmark)
        if split == SPLIT_VAL:
            # One representative image per held-out unique (image_index == unique_index), so every
            # validation pose is unique and never shares its annotation with a training image.
            return [
                unique_index
                for unique_index in range(NUM_UNIQUE_SAMPLES)
                if unique_index < available_images
                and _unique_is_val(unique_index, seed, eval_unique_fraction)
            ]
        # Training: every available image whose UNIQUE pose is NOT in the val set.
        return [
            image_index
            for image_index in range(available_images)
            if not _unique_is_val(image_index % NUM_UNIQUE_SAMPLES, seed, eval_unique_fraction)
        ]

    def unique_indices(self) -> list[int]:
        """Return the distinct unique-pose indices exposed by this split (for leakage tests)."""
        return sorted({image_index % NUM_UNIQUE_SAMPLES for image_index in self._image_indices})

    def __len__(self) -> int:
        return len(self._image_indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if not 0 <= index < len(self._image_indices):
            raise IndexError(f"index {index} out of range for {len(self._image_indices)} samples")
        image_index = self._image_indices[index]
        sample = self._benchmark[image_index]
        unique_index = image_index % NUM_UNIQUE_SAMPLES
        triple = float(self._triple_products[unique_index])
        # Mirror only CONFIDENT left hands: negative sign AND magnitude outside the noise deadzone.
        # Degenerate edge-on poses (|triple| <= deadzone) keep their original chirality.
        is_confident_left = (
            np.sign(triple) != RIGHT_HAND_TRIPLE_SIGN and abs(triple) > CHIRALITY_DEADZONE
        )
        mirror = bool(self._canonicalize and is_confident_left)
        return _benchmark_sample_to_training_dict(
            sample, mirror=mirror, coord_dim=self._coord_dim
        )


class UltralyticsTrainDataset(Dataset[dict[str, torch.Tensor]]):
    """Map-style Ultralytics hand-keypoints training dataset.

    The Ultralytics labels are 2D only, so chirality is ambiguous; by default the hands are used
    AS-IS (no flip), matching the right-hand-only inference assumption as closely as a 2D dataset
    allows. ``canonicalize_handedness`` is exposed but defaults to ``False`` and is a no-op (there
    is no 3D signal to decide a flip from).

    Args:
        data_root: path to the ``ultralytics_handkeypoints`` directory.
        split: ``"train"`` or ``"val"``.
        coord_dim: target coordinate dim (only 2 supported).
        canonicalize_handedness: accepted for API symmetry; ignored (2D is ambiguous).
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = SPLIT_TRAIN,
        *,
        coord_dim: int = COORD_DIM_2D,
        canonicalize_handedness: bool = False,
    ) -> None:
        if split not in SUPPORTED_SPLITS:
            raise ValueError(f"split must be one of {sorted(SUPPORTED_SPLITS)}; got {split!r}")
        if coord_dim not in (COORD_DIM_2D, COORD_DIM_3D):
            raise ValueError(f"coord_dim must be 2 or 3; got {coord_dim}")

        self._coord_dim = coord_dim
        # Materialize once so __len__/__getitem__ are map-style and deterministic.
        benchmark = UltralyticsHandBenchmark(data_root, split=split, limit=None)
        self._samples: list[BenchmarkSample] = list(benchmark.samples())

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if not 0 <= index < len(self._samples):
            raise IndexError(f"index {index} out of range for {len(self._samples)} samples")
        return _benchmark_sample_to_training_dict(
            self._samples[index], mirror=False, coord_dim=self._coord_dim
        )


def _default_freihand_root() -> Path:
    """Repo-relative default path to the FreiHAND data directory."""
    return Path(__file__).resolve().parents[2] / "data" / "external" / "freihand"


def _default_ultralytics_root() -> Path:
    """Repo-relative default path to the Ultralytics hand-keypoints directory."""
    return Path(__file__).resolve().parents[2] / "data" / "external" / "ultralytics_handkeypoints"


def build_real_hand_dataset(
    sources: list[str],
    split: str,
    *,
    hot3d_cache_dir: str | None = None,
    eval_unique_fraction: float = DEFAULT_EVAL_UNIQUE_FRACTION,
    coord_dim: int = COORD_DIM_2D,
    seed: int = DEFAULT_SEED,
) -> Dataset[dict[str, torch.Tensor]]:
    """Assemble the requested real human-hand datasets into one ``ConcatDataset``.

    Args:
        sources: subset of ``{"freihand", "ultralytics"}`` to include.
        split: ``"train"`` or ``"val"``. Both real-hand sources are leakage-safe split; FreiHAND by
            its unique-pose hash, Ultralytics by its native train/val directories.
        hot3d_cache_dir: optional path to a :class:`CachedHot3dDataset` directory. Included only for
            ``split == "train"`` as a MINORITY (real human hands dominate the concat for the domain
            shift the model is being adapted to).
        eval_unique_fraction: FreiHAND held-out unique share.
        coord_dim: only 2 is supported for the real-hand sources.
        seed: stable split-hash seed.

    Returns:
        A :class:`torch.utils.data.ConcatDataset` of the requested datasets.

    Raises:
        ValueError: on an unknown source, unknown split, or empty result.
    """
    if split not in SUPPORTED_SPLITS:
        raise ValueError(f"split must be one of {sorted(SUPPORTED_SPLITS)}; got {split!r}")
    unknown = set(sources) - SUPPORTED_SOURCES
    if unknown:
        raise ValueError(
            f"unknown sources {sorted(unknown)}; supported: {sorted(SUPPORTED_SOURCES)}"
        )

    parts: list[Dataset[dict[str, torch.Tensor]]] = []
    if SOURCE_FREIHAND in sources:
        parts.append(
            FreiHandTrainDataset(
                _default_freihand_root(),
                split=split,
                eval_unique_fraction=eval_unique_fraction,
                coord_dim=coord_dim,
                seed=seed,
            )
        )
    if SOURCE_ULTRALYTICS in sources:
        parts.append(
            UltralyticsTrainDataset(
                _default_ultralytics_root(),
                split=split,
                coord_dim=coord_dim,
            )
        )

    if split == SPLIT_TRAIN and hot3d_cache_dir is not None:
        parts.append(CachedHot3dDataset(hot3d_cache_dir))

    if not parts:
        raise ValueError("no datasets selected; pass at least one source")
    return ConcatDataset(parts)
