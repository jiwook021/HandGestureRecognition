"""One-Euro temporal smoothing for live hand keypoints (1€ filter, Casiez et al. SIGCHI 2012).

Live keypoints jitter frame-to-frame, which destabilises the pinch / drag / zoom interaction
detectors downstream. The 1€ filter is the standard adaptive low-pass filter for noisy interactive
input: it smooths heavily when the signal moves slowly (killing jitter) and relaxes the cutoff when
the signal moves fast (low latency, so it still tracks). The adaptive cutoff is

    cutoff = min_cutoff + beta * |low-passed derivative|

and each scalar channel is filtered by an exponential low-pass whose smoothing factor

    alpha(te, cutoff) = 1 / (1 + tau / te),   tau = 1 / (2 * pi * cutoff)

depends on the real inter-sample interval ``te`` (so irregular frame timing is handled correctly).

This module is numpy-only and pure (no torch / mediapipe / I/O at import time). ``KeypointSmoother``
is what the live pose worker calls once per hand per frame.

Running this file as a script executes the jitter benchmark and writes
``validation/jitter_benchmark.json``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from src.contracts import NUM_KEYPOINTS

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers).                                                           #
# --------------------------------------------------------------------------------------------- #
TWO_PI: float = 2.0 * math.pi
COORD_DIM_2D: int = 2
COORD_DIM_3D: int = 3
DEFAULT_MIN_CUTOFF: float = 1.0
DEFAULT_BETA: float = 0.01
DEFAULT_D_CUTOFF: float = 1.0
INITIAL_DERIVATIVE: float = 0.0
# Smallest inter-sample interval we trust; repeated / non-monotonic live timestamps are clamped to
# this floor instead of dividing by zero.
MIN_TIME_DELTA: float = 1e-6


def _smoothing_factor(time_delta: float, cutoff: float) -> float:
    """Return the exponential-low-pass weight ``alpha = 1 / (1 + tau / te)`` for one step."""
    tau = 1.0 / (TWO_PI * cutoff)
    return 1.0 / (1.0 + tau / time_delta)


def _exponential_lowpass(alpha: float, value: float, previous: float) -> float:
    """One step of an exponential moving average: ``alpha * value + (1 - alpha) * previous``."""
    return alpha * value + (1.0 - alpha) * previous


class OneEuroFilter:
    """Scalar adaptive low-pass (1€) filter for a single noisy time-varying value.

    The first ``filter`` call after construction / ``reset`` initialises the internal state and
    returns its argument unchanged (no history to smooth against yet).
    """

    def __init__(
        self,
        *,
        min_cutoff: float = DEFAULT_MIN_CUTOFF,
        beta: float = DEFAULT_BETA,
        d_cutoff: float = DEFAULT_D_CUTOFF,
    ) -> None:
        if min_cutoff <= 0.0:
            raise ValueError(f"min_cutoff must be > 0, got {min_cutoff}")
        if d_cutoff <= 0.0:
            raise ValueError(f"d_cutoff must be > 0, got {d_cutoff}")
        if beta < 0.0:
            raise ValueError(f"beta must be >= 0, got {beta}")
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._initialised: bool = False
        self._value_prev: float = 0.0
        self._derivative_prev: float = 0.0
        self._timestamp_prev: float = 0.0

    def reset(self) -> None:
        """Clear all history so the next ``filter`` call behaves like the first one again."""
        self._initialised = False
        self._value_prev = 0.0
        self._derivative_prev = 0.0
        self._timestamp_prev = 0.0

    def filter(self, value: float, timestamp: float) -> float:
        """Smooth one scalar sample observed at ``timestamp`` (seconds); return the filtered value.

        Follows the Casiez et al. (2012) reference order: low-pass the derivative first, derive the
        adaptive cutoff from that low-passed derivative, then low-pass the value with it.
        """
        if not self._initialised:
            self._initialised = True
            self._value_prev = value
            self._derivative_prev = INITIAL_DERIVATIVE
            self._timestamp_prev = timestamp
            return value

        time_delta = timestamp - self._timestamp_prev
        if time_delta < MIN_TIME_DELTA:
            time_delta = MIN_TIME_DELTA

        # 1. Raw derivative from the previously *filtered* value, then low-pass it.
        derivative = (value - self._value_prev) / time_delta
        alpha_derivative = _smoothing_factor(time_delta, self._d_cutoff)
        derivative_hat = _exponential_lowpass(alpha_derivative, derivative, self._derivative_prev)

        # 2. Adaptive cutoff grows with speed -> less smoothing / less lag when moving fast.
        cutoff = self._min_cutoff + self._beta * abs(derivative_hat)

        # 3. Low-pass the value with the adaptive cutoff.
        alpha_value = _smoothing_factor(time_delta, cutoff)
        value_hat = _exponential_lowpass(alpha_value, value, self._value_prev)

        self._value_prev = value_hat
        self._derivative_prev = derivative_hat
        self._timestamp_prev = timestamp
        return value_hat


class KeypointSmoother:
    """Per-coordinate 1€ smoother for a whole hand of keypoints.

    Internally holds ``num_keypoints * coord_dim`` independent ``OneEuroFilter`` instances (one per
    scalar coordinate). ``smooth`` accepts either a 2-D ``[num_keypoints, coord_dim]`` array or a
    flat ``[num_keypoints * coord_dim]`` array (row-major: keypoint 0's coords first) and returns
    the smoothed keypoints in the *same* shape it was given. A keypoint array whose element count
    does not match the configured grid is rejected with ``ValueError`` (no silent broadcasting).
    """

    def __init__(
        self,
        *,
        num_keypoints: int = NUM_KEYPOINTS,
        coord_dim: int = COORD_DIM_2D,
        min_cutoff: float = DEFAULT_MIN_CUTOFF,
        beta: float = DEFAULT_BETA,
    ) -> None:
        if num_keypoints <= 0:
            raise ValueError(f"num_keypoints must be > 0, got {num_keypoints}")
        if coord_dim not in (COORD_DIM_2D, COORD_DIM_3D):
            raise ValueError(f"coord_dim must be {COORD_DIM_2D} or {COORD_DIM_3D}, got {coord_dim}")
        self._num_keypoints = num_keypoints
        self._coord_dim = coord_dim
        self._num_channels = num_keypoints * coord_dim
        self._filters: list[OneEuroFilter] = [
            OneEuroFilter(min_cutoff=min_cutoff, beta=beta) for _ in range(self._num_channels)
        ]

    def reset(self) -> None:
        """Reset every per-coordinate filter (e.g. when the hand is lost and re-acquired)."""
        for one_euro in self._filters:
            one_euro.reset()

    def smooth(self, keypoints: np.ndarray, timestamp: float) -> np.ndarray:
        """Smooth one frame of keypoints observed at ``timestamp`` (seconds).

        Accepted shapes: ``[num_keypoints, coord_dim]`` or flat ``[num_keypoints * coord_dim]``.
        Returns an array of the same shape and dtype-family (float) as the input.
        """
        original_shape = keypoints.shape
        flat = np.asarray(keypoints, dtype=np.float64).reshape(-1)
        if flat.size != self._num_channels:
            raise ValueError(
                f"expected {self._num_channels} coordinates "
                f"({self._num_keypoints} keypoints x {self._coord_dim} dims), "
                f"got {flat.size} (input shape {original_shape})"
            )

        smoothed = np.empty_like(flat)
        for channel, one_euro in enumerate(self._filters):
            smoothed[channel] = one_euro.filter(float(flat[channel]), timestamp)
        return smoothed.reshape(original_shape)


# --------------------------------------------------------------------------------------------- #
# Jitter benchmark — run as a script. Pure numpy; proves the smoother kills static jitter while   #
# still tracking real motion.                                                                     #
# --------------------------------------------------------------------------------------------- #
_BENCHMARK_FRAME_SIZE_PX: int = 640  # normalised coords are reported in pixel-equivalents.
_BENCHMARK_NUM_FRAMES: int = 120
_BENCHMARK_FPS: float = 30.0
_BENCHMARK_DT: float = 1.0 / _BENCHMARK_FPS
_BENCHMARK_NOISE_SIGMA: float = 0.01  # normalised [0, 1] coords; ~6.4 px at 640 px.
_BENCHMARK_TRANSLATION_PER_FRAME: float = 0.0025  # normalised; a steady drag across the frame.
_BENCHMARK_SEED: int = 7
_PERCENT: float = 100.0


def _make_base_pose(num_keypoints: int) -> np.ndarray:
    """Return a fixed, plausible ``[num_keypoints, 2]`` normalised hand pose (deterministic)."""
    rng = np.random.default_rng(_BENCHMARK_SEED)
    return rng.uniform(low=0.3, high=0.7, size=(num_keypoints, COORD_DIM_2D))


def _run_jitter_benchmark() -> dict[str, float]:
    """Run the static (jitter) and moving (tracking) benchmarks; return the summary metrics."""
    base_pose = _make_base_pose(NUM_KEYPOINTS)
    noise_rng = np.random.default_rng(_BENCHMARK_SEED + 1)

    # --- Static case: fixed pose + gaussian noise. Measure jitter (std) reduction. ---
    static_smoother = KeypointSmoother(num_keypoints=NUM_KEYPOINTS, coord_dim=COORD_DIM_2D)
    raw_static = np.empty((_BENCHMARK_NUM_FRAMES, NUM_KEYPOINTS, COORD_DIM_2D))
    smoothed_static = np.empty_like(raw_static)
    for frame in range(_BENCHMARK_NUM_FRAMES):
        noisy = base_pose + noise_rng.normal(scale=_BENCHMARK_NOISE_SIGMA, size=base_pose.shape)
        raw_static[frame] = noisy
        smoothed_static[frame] = static_smoother.smooth(noisy, frame * _BENCHMARK_DT)

    raw_std = float(np.mean(np.std(raw_static, axis=0)))
    smoothed_std = float(np.mean(np.std(smoothed_static, axis=0)))
    std_reduction_pct = (1.0 - smoothed_std / raw_std) * _PERCENT

    # --- Moving case: pose translating at constant velocity + noise. Measure tracking RMSE. ---
    moving_smoother = KeypointSmoother(num_keypoints=NUM_KEYPOINTS, coord_dim=COORD_DIM_2D)
    move_rng = np.random.default_rng(_BENCHMARK_SEED + 2)
    squared_error_sum = 0.0
    squared_error_count = 0
    for frame in range(_BENCHMARK_NUM_FRAMES):
        offset = frame * _BENCHMARK_TRANSLATION_PER_FRAME
        clean = base_pose + offset
        noisy = clean + move_rng.normal(scale=_BENCHMARK_NOISE_SIGMA, size=base_pose.shape)
        smoothed = moving_smoother.smooth(noisy, frame * _BENCHMARK_DT)
        # Compare the smoothed estimate against the noise-free ground-truth trajectory.
        squared_error_sum += float(np.sum((smoothed - clean) ** 2))
        squared_error_count += clean.size
    tracking_rmse_norm = math.sqrt(squared_error_sum / squared_error_count)

    return {
        "raw_std": raw_std,
        "smoothed_std": smoothed_std,
        "std_reduction_pct": std_reduction_pct,
        "tracking_rmse_norm": tracking_rmse_norm,
        "tracking_rmse_px": tracking_rmse_norm * _BENCHMARK_FRAME_SIZE_PX,
        "frame_size_px": float(_BENCHMARK_FRAME_SIZE_PX),
        "num_frames": float(_BENCHMARK_NUM_FRAMES),
        "fps": _BENCHMARK_FPS,
        "noise_sigma_norm": _BENCHMARK_NOISE_SIGMA,
    }


def main() -> None:
    """Run the jitter benchmark, write ``validation/jitter_benchmark.json``, print a summary."""
    metrics = _run_jitter_benchmark()
    repo_root = Path(__file__).resolve().parents[2]
    output_path = repo_root / "validation" / "jitter_benchmark.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2) + "\n")

    print("One-Euro keypoint jitter benchmark")
    print(f"  frames={int(metrics['num_frames'])} @ {metrics['fps']:.0f} fps, "
          f"noise sigma={metrics['noise_sigma_norm']:.3f} norm "
          f"(~{metrics['noise_sigma_norm'] * _BENCHMARK_FRAME_SIZE_PX:.1f} px)")
    print(f"  static raw std   : {metrics['raw_std']:.5f} norm "
          f"({metrics['raw_std'] * _BENCHMARK_FRAME_SIZE_PX:.2f} px)")
    print(f"  static smoothed  : {metrics['smoothed_std']:.5f} norm "
          f"({metrics['smoothed_std'] * _BENCHMARK_FRAME_SIZE_PX:.2f} px)")
    print(f"  std reduction    : {metrics['std_reduction_pct']:.1f}%")
    print(f"  tracking RMSE    : {metrics['tracking_rmse_norm']:.5f} norm "
          f"({metrics['tracking_rmse_px']:.2f} px)")
    print(f"  wrote {output_path}")


if __name__ == "__main__":
    main()
