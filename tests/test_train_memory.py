"""Tests for the VRAM/RAM safety layer — ``src.cuda_memory`` helpers and a GPU train smoke.

The helper tests are hermetic (CPU only, no real CUDA needed): they exercise the OOM classifier and
the batch-size probe with fake exceptions. The end-to-end GPU test is marked ``gpu`` and skipped
when no CUDA device is present.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch

from src.cuda_memory import find_safe_batch_size, is_cuda_oom
from src.train import _resolve_loader_policy


# --------------------------------------------------------------------------------------------- #
# is_cuda_oom                                                                                     #
# --------------------------------------------------------------------------------------------- #
def test_is_cuda_oom_true_for_out_of_memory_runtime_error() -> None:
    """A RuntimeError whose message mentions out-of-memory classifies as a CUDA OOM."""
    assert is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))


def test_is_cuda_oom_is_case_insensitive() -> None:
    """The substring match ignores case so allocator variants are still caught."""
    assert is_cuda_oom(RuntimeError("cuda OUT OF MEMORY"))


def test_is_cuda_oom_false_for_unrelated_error() -> None:
    """An ordinary error is not misclassified as OOM, so it still propagates."""
    assert not is_cuda_oom(RuntimeError("shape mismatch in matmul"))
    assert not is_cuda_oom(ValueError("bad argument"))


# --------------------------------------------------------------------------------------------- #
# find_safe_batch_size                                                                            #
# --------------------------------------------------------------------------------------------- #
def test_find_safe_batch_size_returns_start_when_no_oom() -> None:
    """When the trial step never raises, the configured start batch size is returned unchanged."""
    attempted: list[int] = []

    def never_oom(batch_size: int) -> None:
        attempted.append(batch_size)

    chosen = find_safe_batch_size(never_oom, start_batch_size=8)
    assert chosen == 8
    assert attempted == [8]


def test_find_safe_batch_size_halves_until_it_fits() -> None:
    """When large batches OOM, the probe halves down to the largest size that fits."""
    fits_at_or_below = 2
    attempted: list[int] = []

    def oom_above_threshold(batch_size: int) -> None:
        attempted.append(batch_size)
        if batch_size > fits_at_or_below:
            raise RuntimeError("CUDA out of memory")

    chosen = find_safe_batch_size(oom_above_threshold, start_batch_size=8)
    assert chosen == fits_at_or_below
    assert attempted == [8, 4, 2]  # halving 8 -> 4 -> 2, succeeds at 2


def test_find_safe_batch_size_returns_floor_when_even_min_ooms() -> None:
    """If every size OOMs, the probe stops at the floor rather than looping forever."""

    def always_oom(batch_size: int) -> None:
        raise RuntimeError("CUDA out of memory")

    chosen = find_safe_batch_size(always_oom, start_batch_size=4, min_batch_size=1)
    assert chosen == 1


def test_find_safe_batch_size_reraises_non_oom() -> None:
    """A non-OOM error from the trial step propagates instead of triggering a halving retry."""

    def raises_value_error(batch_size: int) -> None:
        raise ValueError("not an OOM")

    with pytest.raises(ValueError, match="not an OOM"):
        find_safe_batch_size(raises_value_error, start_batch_size=4)


# --------------------------------------------------------------------------------------------- #
# loader worker / RAM policy matrix                                                               #
# --------------------------------------------------------------------------------------------- #
def _args(*, cache_dir: str | None) -> argparse.Namespace:
    return argparse.Namespace(cache_dir=cache_dir)


def test_temporal_cache_policy_is_ram_safe() -> None:
    """Temporal + cache path caps workers and disables pin/persistence to protect system RAM."""
    policy = _resolve_loader_policy(
        _args(cache_dir="/tmp/cache"),
        {"num_workers": 8},
        torch.device("cuda"),
        is_temporal=True,
    )
    assert policy.num_workers <= 2
    assert policy.pin_memory is False
    assert policy.persistent_workers is False


def test_cnn_cache_policy_keeps_fast_settings() -> None:
    """CNN (single-frame) cache path honors yaml workers with pinned, persistent workers."""
    policy = _resolve_loader_policy(
        _args(cache_dir="/tmp/cache"),
        {"num_workers": 8},
        torch.device("cuda"),
        is_temporal=False,
    )
    assert policy.num_workers == 8
    assert policy.pin_memory is True
    assert policy.persistent_workers is True


def test_vrs_synthetic_policy_is_single_process() -> None:
    """The VRS/synthetic path (no cache-dir) stays single-process regardless of model kind."""
    policy = _resolve_loader_policy(
        _args(cache_dir=None),
        {"num_workers": 8},
        torch.device("cpu"),
        is_temporal=True,
    )
    assert policy.num_workers == 0
    assert policy.persistent_workers is False


# --------------------------------------------------------------------------------------------- #
# GPU end-to-end smoke (skipped without CUDA)                                                     #
# --------------------------------------------------------------------------------------------- #
@pytest.mark.gpu
def test_gru_synthetic_trains_one_epoch_on_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A synthetic GRU trains one full epoch on CUDA under the VRAM cap without OOM/crash."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")

    import sys

    from src import train

    output_dir = tmp_path / "gru_gpu_smoke"
    argv = [
        "src.train",
        "--model", "gru",
        "--synthetic",
        "--epochs", "1",
        "--device", "cuda",
        "--output-dir", str(output_dir),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    train.main()

    checkpoint = output_dir / "gru" / "model.pt"
    assert checkpoint.is_file(), "training did not complete / no checkpoint written"
