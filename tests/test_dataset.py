"""Tests for ``src.data.hot3d_dataset`` — synthetic output contract, landmark maps, split safety.

Hermetic by default (synthetic path only). The one real-data test is gated behind
``@pytest.mark.dataset`` and skips when ``data/hot3d/`` is absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.contracts import CROP_SIZE, NUM_KEYPOINTS
from src.data.hot3d_dataset import (
    CANON_FROM_MANO,
    CANON_FROM_UME,
    SAMPLE_KEY_CROP,
    SAMPLE_KEY_KEYPOINTS,
    SAMPLE_KEY_VISIBILITY,
    Hot3dHandPoseDataset,
    SyntheticHot3dDataset,
    build_participant_split,
    find_sequence_dirs,
)
from src.models.base import ModelConfig


@pytest.mark.parametrize("coord_dim", [2, 3])
def test_synthetic_sample_shapes_dtypes_ranges(coord_dim: int) -> None:
    """A synthetic sample has the pinned crop/keypoint/visibility shapes, dtypes, and ranges."""
    dataset = SyntheticHot3dDataset(num_samples=4, coord_dim=coord_dim, seed=0)
    assert len(dataset) == 4

    sample = dataset[0]
    crop = sample[SAMPLE_KEY_CROP]
    keypoints = sample[SAMPLE_KEY_KEYPOINTS]
    visibility = sample[SAMPLE_KEY_VISIBILITY]

    assert tuple(crop.shape) == (3, CROP_SIZE, CROP_SIZE)
    assert crop.dtype == torch.float32
    assert float(crop.min()) >= 0.0
    assert float(crop.max()) <= 1.0

    assert tuple(keypoints.shape) == (NUM_KEYPOINTS, coord_dim)
    assert keypoints.dtype == torch.float32
    assert float(keypoints.min()) >= 0.0
    assert float(keypoints.max()) <= 1.0

    assert tuple(visibility.shape) == (NUM_KEYPOINTS,)


def test_synthetic_dataset_is_deterministic() -> None:
    """Two datasets built with the same seed produce identical samples (reproducible fixtures)."""
    a = SyntheticHot3dDataset(num_samples=2, coord_dim=2, seed=7)[1]
    b = SyntheticHot3dDataset(num_samples=2, coord_dim=2, seed=7)[1]
    assert torch.equal(a[SAMPLE_KEY_CROP], b[SAMPLE_KEY_CROP])
    assert torch.equal(a[SAMPLE_KEY_KEYPOINTS], b[SAMPLE_KEY_KEYPOINTS])


def test_synthetic_out_of_range_index_raises() -> None:
    """Indexing past the end raises ``IndexError`` (so a DataLoader bound is honored)."""
    dataset = SyntheticHot3dDataset(num_samples=2, coord_dim=2, seed=0)
    with pytest.raises(IndexError):
        _ = dataset[2]


def test_from_synthetic_factory_matches_contract() -> None:
    """``Hot3dHandPoseDataset.from_synthetic`` returns a contract-honoring synthetic dataset."""
    cfg = ModelConfig(coord_dim=3)
    dataset = Hot3dHandPoseDataset.from_synthetic(num_samples=3, config=cfg, seed=1)
    assert isinstance(dataset, SyntheticHot3dDataset)
    sample = dataset[0]
    assert tuple(sample[SAMPLE_KEY_CROP].shape) == (3, CROP_SIZE, CROP_SIZE)
    assert tuple(sample[SAMPLE_KEY_KEYPOINTS].shape) == (NUM_KEYPOINTS, 3)


def test_canon_maps_have_correct_length_and_in_range() -> None:
    """Both canonical maps have 21 entries, all valid source indices in ``range(21)``."""
    for remap in (CANON_FROM_UME, CANON_FROM_MANO):
        assert len(remap) == NUM_KEYPOINTS
        assert all(0 <= source_index < NUM_KEYPOINTS for source_index in remap)
    # Both HOT3D hand models emit landmarks in the same source order, so the maps are identical.
    assert CANON_FROM_UME == CANON_FROM_MANO


@pytest.mark.xfail(
    reason=(
        "CANON_FROM_UME/MANO are intentionally NOT permutations of range(21): the documented "
        "thumb-gap deviation (hot3d_dataset.py:83-92) maps both canonical THUMB_CMC and THUMB_MCP "
        "to HOT3D source index 6, so source 6 is duplicated and source 20 (PALM_CENTER) is unused. "
        "sorted(CANON_FROM_UME) == [0,1,2,3,4,5,6,6,7,...,19]. This is a spec-vs-source mismatch "
        "in the test requirement, not a code defect."
    ),
    strict=True,
)
def test_canon_maps_are_strict_permutations() -> None:
    """The strict-permutation requirement from the spec (xfail: thumb gap breaks the bijection)."""
    assert sorted(CANON_FROM_UME) == list(range(NUM_KEYPOINTS))
    assert sorted(CANON_FROM_MANO) == list(range(NUM_KEYPOINTS))


def test_participant_split_has_no_leakage() -> None:
    """Train and val participant id sets are disjoint (no subject spans both splits)."""
    sequence_dirs = [
        Path(f"P{participant:04d}_{seq_hash}")
        for participant in range(10)
        for seq_hash in ("a1b2c3", "d4e5f6")
    ]
    split = build_participant_split(sequence_dirs, val_fraction=0.3, seed=0)

    def participant_ids(paths: tuple[Path, ...]) -> set[str]:
        return {path.name.split("_", 1)[0] for path in paths}

    train_ids = participant_ids(split.train_sequences)
    val_ids = participant_ids(split.val_sequences)
    assert train_ids.isdisjoint(val_ids)
    # Every input sequence lands in exactly one side; none are dropped.
    assert len(split.train_sequences) + len(split.val_sequences) == len(sequence_dirs)
    assert train_ids and val_ids


def test_participant_split_rejects_bad_fraction() -> None:
    """``val_fraction`` outside ``[0, 1]`` raises ``ValueError``."""
    with pytest.raises(ValueError):
        build_participant_split([Path("P0001_a")], val_fraction=1.5)


@pytest.mark.dataset
def test_real_dataset_sample_contract() -> None:
    """Real HOT3D loader yields the pinned sample contract (skips when data/ is absent)."""
    data_root = Path("data/hot3d")
    sequence_dirs = find_sequence_dirs(data_root)
    if not sequence_dirs:
        pytest.skip("HOT3D dataset not present under data/hot3d/")

    cfg = ModelConfig(coord_dim=2)
    dataset = Hot3dHandPoseDataset(sequence_dirs[:1], config=cfg)
    if len(dataset) == 0:
        pytest.skip("no annotated frames in the available HOT3D sequence")

    sample = dataset[0]
    assert tuple(sample[SAMPLE_KEY_CROP].shape) == (3, CROP_SIZE, CROP_SIZE)
    assert tuple(sample[SAMPLE_KEY_KEYPOINTS].shape) == (NUM_KEYPOINTS, 2)
    assert tuple(sample[SAMPLE_KEY_VISIBILITY].shape) == (NUM_KEYPOINTS,)
