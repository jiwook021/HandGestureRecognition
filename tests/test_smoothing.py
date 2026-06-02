"""Hermetic unit tests for the One-Euro keypoint smoother.

Every signal is a deterministic numpy construction (seeded noise, no torch / mediapipe / real
data). Tests cover the scalar ``OneEuroFilter`` (first-call passthrough, variance reduction on a
noisy constant, bounded lag on a ramp) and the ``KeypointSmoother`` grid (shape preservation for
``[21, 2]`` / ``[21, 3]``, jitter reduction on a noisy-static hand, and ``reset`` clearing state).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.contracts import NUM_KEYPOINTS  # noqa: E402
from src.interaction.smoothing import (  # noqa: E402
    COORD_DIM_2D,
    COORD_DIM_3D,
    KeypointSmoother,
    OneEuroFilter,
)

_FPS: float = 30.0
_DT: float = 1.0 / _FPS
_NUM_FRAMES: int = 120
_SEED: int = 13
_NOISE_SIGMA: float = 0.02
_CONSTANT_VALUE: float = 5.0
_VARIANCE_FRACTION_MAX: float = 0.5  # smoothed variance must be < half the raw variance.
_STD_REDUCTION_MIN: float = 0.5  # at least 50% jitter (std) reduction.


def _timestamps(num_frames: int) -> np.ndarray:
    """Return evenly spaced timestamps (seconds) for ``num_frames`` samples."""
    return np.arange(num_frames, dtype=np.float64) * _DT


# --------------------------------------------------------------------------------------------- #
# OneEuroFilter                                                                                  #
# --------------------------------------------------------------------------------------------- #
def test_first_call_returns_input_unchanged() -> None:
    one_euro = OneEuroFilter()
    first = one_euro.filter(_CONSTANT_VALUE, 0.0)
    assert first == _CONSTANT_VALUE


def test_noisy_constant_reduces_variance() -> None:
    rng = np.random.default_rng(_SEED)
    noisy = _CONSTANT_VALUE + rng.normal(scale=_NOISE_SIGMA, size=_NUM_FRAMES)
    times = _timestamps(_NUM_FRAMES)

    one_euro = OneEuroFilter()
    smoothed = np.array(
        [one_euro.filter(float(v), float(t)) for v, t in zip(noisy, times, strict=True)]
    )

    # Skip the first sample (passthrough) when comparing steady-state variance.
    raw_var = float(np.var(noisy[1:]))
    smoothed_var = float(np.var(smoothed[1:]))
    assert smoothed_var < _VARIANCE_FRACTION_MAX * raw_var


def test_ramp_tracks_with_bounded_lag() -> None:
    slope_per_second = 2.0
    times = _timestamps(_NUM_FRAMES)
    ramp = slope_per_second * times

    one_euro = OneEuroFilter(min_cutoff=1.0, beta=0.5)
    smoothed = np.array(
        [one_euro.filter(float(v), float(t)) for v, t in zip(ramp, times, strict=True)]
    )

    # After the transient, the steady-state lag of a low-pass on a ramp is bounded and constant.
    steady_lag = float(np.mean(np.abs(ramp[-20:] - smoothed[-20:])))
    max_lag = slope_per_second * (10.0 * _DT)  # well under 10 frames of slope.
    assert steady_lag < max_lag


def test_reset_restores_first_call_behaviour() -> None:
    one_euro = OneEuroFilter()
    one_euro.filter(1.0, 0.0)
    one_euro.filter(2.0, _DT)
    one_euro.reset()
    # After reset the next call is a passthrough again.
    assert one_euro.filter(9.0, 0.0) == 9.0


@pytest.mark.parametrize("bad_kwargs", [{"min_cutoff": 0.0}, {"d_cutoff": -1.0}, {"beta": -0.1}])
def test_invalid_construction_raises(bad_kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        OneEuroFilter(**bad_kwargs)


def test_non_monotonic_timestamp_does_not_crash() -> None:
    one_euro = OneEuroFilter()
    one_euro.filter(1.0, 1.0)
    # Repeated / backwards timestamp must be clamped, not divide-by-zero.
    result = one_euro.filter(1.0, 1.0)
    assert np.isfinite(result)


# --------------------------------------------------------------------------------------------- #
# KeypointSmoother                                                                               #
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("coord_dim", [COORD_DIM_2D, COORD_DIM_3D])
def test_smooth_preserves_2d_shape(coord_dim: int) -> None:
    smoother = KeypointSmoother(num_keypoints=NUM_KEYPOINTS, coord_dim=coord_dim)
    rng = np.random.default_rng(_SEED)
    keypoints = rng.uniform(size=(NUM_KEYPOINTS, coord_dim))
    out = smoother.smooth(keypoints, 0.0)
    assert out.shape == (NUM_KEYPOINTS, coord_dim)


@pytest.mark.parametrize("coord_dim", [COORD_DIM_2D, COORD_DIM_3D])
def test_smooth_accepts_flat_shape(coord_dim: int) -> None:
    smoother = KeypointSmoother(num_keypoints=NUM_KEYPOINTS, coord_dim=coord_dim)
    rng = np.random.default_rng(_SEED)
    flat = rng.uniform(size=(NUM_KEYPOINTS * coord_dim,))
    out = smoother.smooth(flat, 0.0)
    assert out.shape == (NUM_KEYPOINTS * coord_dim,)


def test_first_frame_passthrough() -> None:
    smoother = KeypointSmoother(num_keypoints=NUM_KEYPOINTS, coord_dim=COORD_DIM_2D)
    rng = np.random.default_rng(_SEED)
    keypoints = rng.uniform(size=(NUM_KEYPOINTS, COORD_DIM_2D))
    out = smoother.smooth(keypoints, 0.0)
    np.testing.assert_allclose(out, keypoints)


def test_shape_mismatch_raises() -> None:
    smoother = KeypointSmoother(num_keypoints=NUM_KEYPOINTS, coord_dim=COORD_DIM_2D)
    rng = np.random.default_rng(_SEED)
    wrong = rng.uniform(size=(NUM_KEYPOINTS, COORD_DIM_3D))  # 63 values into a 42-channel grid.
    with pytest.raises(ValueError):
        smoother.smooth(wrong, 0.0)


def test_reduces_std_on_noisy_static_keypoints() -> None:
    base_pose = np.random.default_rng(_SEED).uniform(low=0.3, high=0.7, size=(NUM_KEYPOINTS, 2))
    noise_rng = np.random.default_rng(_SEED + 1)
    smoother = KeypointSmoother(num_keypoints=NUM_KEYPOINTS, coord_dim=COORD_DIM_2D)
    times = _timestamps(_NUM_FRAMES)

    raw = np.empty((_NUM_FRAMES, NUM_KEYPOINTS, COORD_DIM_2D))
    smoothed = np.empty_like(raw)
    for frame, timestamp in enumerate(times):
        noisy = base_pose + noise_rng.normal(scale=_NOISE_SIGMA, size=base_pose.shape)
        raw[frame] = noisy
        smoothed[frame] = smoother.smooth(noisy, float(timestamp))

    raw_std = float(np.mean(np.std(raw, axis=0)))
    smoothed_std = float(np.mean(np.std(smoothed, axis=0)))
    assert smoothed_std < (1.0 - _STD_REDUCTION_MIN) * raw_std


def test_reset_clears_grid_state() -> None:
    smoother = KeypointSmoother(num_keypoints=NUM_KEYPOINTS, coord_dim=COORD_DIM_2D)
    rng = np.random.default_rng(_SEED)
    first = rng.uniform(size=(NUM_KEYPOINTS, COORD_DIM_2D))
    smoother.smooth(first, 0.0)
    smoother.smooth(rng.uniform(size=(NUM_KEYPOINTS, COORD_DIM_2D)), _DT)
    smoother.reset()
    # After reset the next frame is a passthrough again.
    fresh = rng.uniform(size=(NUM_KEYPOINTS, COORD_DIM_2D))
    np.testing.assert_allclose(smoother.smooth(fresh, 0.0), fresh)


def test_invalid_coord_dim_raises() -> None:
    with pytest.raises(ValueError):
        KeypointSmoother(coord_dim=4)
