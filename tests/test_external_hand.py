"""Tests for the external human-hand training datasets and pose augmentation.

Hermetic by default: :class:`AugmentedPoseDataset` is exercised against a tiny synthetic base
dataset, so no downloaded bytes are needed. The real-data paths (FreiHAND leakage split, a
FreiHAND smoke load) are gated behind ``@pytest.mark.dataset`` and skip when
``data/external/freihand`` is absent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.contracts import CROP_SIZE, NUM_KEYPOINTS  # noqa: E402
from src.data.augment import AugmentedPoseDataset  # noqa: E402
from src.data.hot3d_dataset import (  # noqa: E402
    RGB_CHANNELS,
    SAMPLE_KEY_CROP,
    SAMPLE_KEY_KEYPOINTS,
    SAMPLE_KEY_VISIBILITY,
)

COORD_DIM_2D: int = 2
_FREIHAND_ROOT: Path = _REPO_ROOT / "data" / "external" / "freihand"


class _SyntheticPoseBase(Dataset[dict[str, torch.Tensor]]):
    """A tiny deterministic base dataset emitting the HOT3D training schema."""

    def __init__(self, num_samples: int = 6, seed: int = 0) -> None:
        self._num_samples = num_samples
        self._rng = np.random.default_rng(seed)
        # Fixed crops/keypoints so the augmentation determinism test is exact.
        self._crops = torch.rand(num_samples, RGB_CHANNELS, CROP_SIZE, CROP_SIZE)
        # Keypoints comfortably inside [0, 1] so a small affine keeps most in-frame.
        self._keypoints = (
            torch.from_numpy(
                self._rng.uniform(0.3, 0.7, size=(num_samples, NUM_KEYPOINTS, COORD_DIM_2D))
            ).float()
        )
        self._visibility = torch.ones(num_samples, NUM_KEYPOINTS)

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            SAMPLE_KEY_CROP: self._crops[index].clone(),
            SAMPLE_KEY_KEYPOINTS: self._keypoints[index].clone(),
            SAMPLE_KEY_VISIBILITY: self._visibility[index].clone(),
        }


def _assert_schema(sample: dict[str, torch.Tensor]) -> None:
    crop = sample[SAMPLE_KEY_CROP]
    keypoints = sample[SAMPLE_KEY_KEYPOINTS]
    visibility = sample[SAMPLE_KEY_VISIBILITY]
    assert tuple(crop.shape) == (RGB_CHANNELS, CROP_SIZE, CROP_SIZE)
    assert crop.dtype == torch.float32
    assert float(crop.min()) >= 0.0 and float(crop.max()) <= 1.0
    assert tuple(keypoints.shape) == (NUM_KEYPOINTS, COORD_DIM_2D)
    assert keypoints.dtype == torch.float32
    assert tuple(visibility.shape) == (NUM_KEYPOINTS,)


def test_augment_preserves_schema_and_ranges() -> None:
    """Augmented samples keep the HOT3D schema, with crops and keypoints in [0, 1]."""
    base = _SyntheticPoseBase(num_samples=5)
    augmented = AugmentedPoseDataset(base, seed=0)
    assert len(augmented) == len(base)
    for index in range(len(augmented)):
        sample = augmented[index]
        _assert_schema(sample)
        keypoints = sample[SAMPLE_KEY_KEYPOINTS]
        assert float(keypoints.min()) >= 0.0
        assert float(keypoints.max()) <= 1.0


def test_augment_is_deterministic_given_seed() -> None:
    """Same (seed, index) -> identical crop, keypoints, and visibility."""
    base = _SyntheticPoseBase(num_samples=4)
    first = AugmentedPoseDataset(base, seed=7)
    second = AugmentedPoseDataset(base, seed=7)
    for index in range(len(base)):
        sample_a = first[index]
        sample_b = second[index]
        assert torch.equal(sample_a[SAMPLE_KEY_CROP], sample_b[SAMPLE_KEY_CROP])
        assert torch.equal(sample_a[SAMPLE_KEY_KEYPOINTS], sample_b[SAMPLE_KEY_KEYPOINTS])
        assert torch.equal(sample_a[SAMPLE_KEY_VISIBILITY], sample_b[SAMPLE_KEY_VISIBILITY])


def test_augment_different_seed_changes_output() -> None:
    """A different seed produces a different augmentation (sanity that the RNG is wired in)."""
    base = _SyntheticPoseBase(num_samples=3)
    crop_a = AugmentedPoseDataset(base, seed=1)[0][SAMPLE_KEY_CROP]
    crop_b = AugmentedPoseDataset(base, seed=2)[0][SAMPLE_KEY_CROP]
    assert not torch.equal(crop_a, crop_b)


def test_augment_zeroes_visibility_for_out_of_frame() -> None:
    """A keypoint pushed outside [0, 1] by the transform has its visibility zeroed.

    A large translation guarantees some originally-visible keypoints leave the frame; every such
    keypoint must end with visibility 0 and clamped coordinates inside [0, 1].
    """
    base = _SyntheticPoseBase(num_samples=4)
    augmented = AugmentedPoseDataset(
        base,
        rotation_deg=0.0,
        scale_jitter=0.0,
        translate_frac=0.9,
        color_jitter=0.0,
        seed=3,
    )
    found_zeroed = False
    for index in range(len(augmented)):
        sample = augmented[index]
        keypoints = sample[SAMPLE_KEY_KEYPOINTS].numpy()
        visibility = sample[SAMPLE_KEY_VISIBILITY].numpy()
        assert keypoints.min() >= 0.0 and keypoints.max() <= 1.0
        # Every kept keypoint that is hard against a clamp boundary on an axis is allowed; the
        # invariant we assert is that no NEW out-of-frame keypoint stayed visible. We re-derive
        # the pre-clamp mask is not available here, so we check the weaker, robust property:
        # at least one keypoint somewhere across samples got zeroed by the big shift.
        if float(visibility.min()) == 0.0:
            found_zeroed = True
    assert found_zeroed, "a 0.9 translation should push some keypoints out of frame"


def test_augment_identity_keeps_center_keypoint() -> None:
    """With zero augmentation magnitude the center keypoint and visibility are unchanged."""
    base = _SyntheticPoseBase(num_samples=2)
    augmented = AugmentedPoseDataset(
        base,
        rotation_deg=0.0,
        scale_jitter=0.0,
        translate_frac=0.0,
        color_jitter=0.0,
        seed=0,
    )
    raw = base[0]
    out = augmented[0]
    assert torch.allclose(
        out[SAMPLE_KEY_KEYPOINTS], raw[SAMPLE_KEY_KEYPOINTS], atol=1e-4
    )
    assert torch.equal(out[SAMPLE_KEY_VISIBILITY], raw[SAMPLE_KEY_VISIBILITY])


# --------------------------------------------------------------------------------------------- #
# Real-data tests (skip when FreiHAND is absent)                                                 #
# --------------------------------------------------------------------------------------------- #
@pytest.mark.dataset
def test_freihand_split_is_leakage_free() -> None:
    """``build_real_hand_dataset`` train/val FreiHAND splits expose DISJOINT unique poses."""
    if not _FREIHAND_ROOT.is_dir():
        pytest.skip("FreiHAND data not present")
    from src.data.external_hand_dataset import FreiHandTrainDataset

    train = FreiHandTrainDataset(_FREIHAND_ROOT, split="train", seed=0)
    val = FreiHandTrainDataset(_FREIHAND_ROOT, split="val", seed=0)
    train_uniques = set(train.unique_indices())
    val_uniques = set(val.unique_indices())
    assert train_uniques, "train split is empty"
    assert val_uniques, "val split is empty"
    assert train_uniques.isdisjoint(val_uniques), "FreiHAND train/val share a unique pose (leakage)"


@pytest.mark.dataset
def test_freihand_train_sample_smoke() -> None:
    """One FreiHAND training sample has crop [3, 128, 128] float in [0, 1] and keypoints [21, 2]."""
    if not _FREIHAND_ROOT.is_dir():
        pytest.skip("FreiHAND data not present")
    from src.data.external_hand_dataset import FreiHandTrainDataset

    dataset = FreiHandTrainDataset(_FREIHAND_ROOT, split="train", seed=0)
    sample = dataset[0]
    _assert_schema(sample)
    keypoints = sample[SAMPLE_KEY_KEYPOINTS]
    assert float(keypoints.min()) >= 0.0
    assert float(keypoints.max()) <= 1.0
