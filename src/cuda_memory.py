"""CUDA-API-backed VRAM/RAM safety helpers shared by training and the inference benchmark.

The point is a *provable* guarantee that a run never exceeds the GPU's free VRAM: we read the
currently-free VRAM via :func:`torch.cuda.mem_get_info` and hand the driver a hard per-process cap
via :func:`torch.cuda.set_per_process_memory_fraction` (a fraction of TOTAL VRAM). On top of the
cap we add an OOM-aware batch-size probe (:func:`find_safe_batch_size`) that runs one real
forward+backward at a trial batch size and halves on out-of-memory until it fits — so the chosen
batch size is empirically known to run on the device at hand. Every helper is a no-op on CPU.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable

import torch

logger = logging.getLogger("src.cuda_memory")

# --------------------------------------------------------------------------------------------- #
# Named constants (no magic numbers in the body)                                                 #
# --------------------------------------------------------------------------------------------- #
BYTES_PER_GIB: float = 1024.0**3  # bytes -> gibibytes for human-readable VRAM logging
DEFAULT_FREE_FRACTION: float = 0.85  # cap the process at 85% of CURRENTLY-FREE VRAM
BATCH_SIZE_HALVING_FACTOR: int = 2  # each OOM retry halves the trial batch size
MIN_BATCH_SIZE_DEFAULT: int = 1

# Substring CUDA raises in a generic ``RuntimeError`` when the allocator is out of device memory.
_CUDA_OOM_MESSAGE: str = "out of memory"


def cap_cuda_memory(device: torch.device, free_fraction: float = DEFAULT_FREE_FRACTION) -> None:
    """Hard-cap this process to ``free_fraction`` of the device's CURRENTLY-FREE VRAM.

    Reads ``free, total`` via :func:`torch.cuda.mem_get_info` and sets a per-process fraction of
    TOTAL VRAM equal to ``free_fraction * free / total`` (the driver's API is total-relative). After
    this call the CUDA allocator refuses any request that would push the process past the cap, so a
    run can never exhaust the GPU. No-op when ``device`` is not CUDA.

    Args:
        device: target device; only ``device.type == "cuda"`` does anything.
        free_fraction: fraction of the currently-free VRAM the process may use, in ``(0, 1]``.
    """
    if device.type != "cuda":
        return
    # set_per_process_memory_fraction / mem_get_info need an explicit device index; a bare
    # ``torch.device("cuda")`` carries none, so fall back to the current device.
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
    fraction_of_total = free_fraction * (free_bytes / total_bytes)
    torch.cuda.set_per_process_memory_fraction(fraction_of_total, device_index)
    logger.info(
        "VRAM cap on %s: free=%.2f GiB total=%.2f GiB -> per-process cap=%.1f%% of total "
        "(%.2f GiB usable)",
        device,
        free_bytes / BYTES_PER_GIB,
        total_bytes / BYTES_PER_GIB,
        fraction_of_total * 100.0,
        fraction_of_total * total_bytes / BYTES_PER_GIB,
    )


def release_cuda(device: torch.device | None = None) -> None:
    """Free Python-unreachable tensors and return cached blocks to the CUDA allocator.

    Runs :func:`gc.collect` then :func:`torch.cuda.empty_cache` when CUDA is available. Call between
    models (so a chained cnn->gru->transformer driver does not accumulate VRAM) and after every OOM
    so a probe or retry does not leak the failed allocation.

    Args:
        device: unused beyond documentation; ``empty_cache`` is global. Kept for call-site clarity.
    """
    del device  # empty_cache is device-global; the parameter only documents intent at call sites
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_cuda_oom(exc: BaseException) -> bool:
    """Classify ``exc`` as a CUDA out-of-memory error.

    True for :class:`torch.cuda.OutOfMemoryError` (when the running torch build defines it) or any
    :class:`RuntimeError` whose message contains "out of memory" (case-insensitive). False for every
    other exception, so unrelated runtime errors still propagate.

    Args:
        exc: the caught exception.

    Returns:
        Whether ``exc`` represents a CUDA OOM.
    """
    oom_type: type[BaseException] | tuple[()] = getattr(torch.cuda, "OutOfMemoryError", ())
    if oom_type and isinstance(exc, oom_type):
        return True
    return isinstance(exc, RuntimeError) and _CUDA_OOM_MESSAGE in str(exc).lower()


def find_safe_batch_size(
    try_one_step: Callable[[int], None],
    start_batch_size: int,
    min_batch_size: int = MIN_BATCH_SIZE_DEFAULT,
) -> int:
    """Return the largest batch size (<= ``start_batch_size``) that runs one real step without OOM.

    Calls ``try_one_step(bs)`` — which must run ONE real forward+backward (+optimizer step) at batch
    ``bs`` — starting at ``start_batch_size`` and halving on CUDA OOM until a step succeeds or the
    floor ``min_batch_size`` is reached. Every failed attempt releases device memory so the probe
    itself never leaks. Non-OOM exceptions propagate unchanged.

    Args:
        try_one_step: runs one real training step at the given batch size; raises on OOM.
        start_batch_size: the desired (configured) batch size to start probing from.
        min_batch_size: the smallest batch size to attempt before giving up.

    Returns:
        The largest batch size that completed a step, never below ``min_batch_size``.
    """
    batch_size = max(start_batch_size, min_batch_size)
    while True:
        try:
            try_one_step(batch_size)
        except Exception as exc:  # re-raise non-OOM below; OOM is handled
            if not is_cuda_oom(exc):
                raise
            release_cuda()
            if batch_size <= min_batch_size:
                logger.warning(
                    "batch size %d still OOMs at the floor; using min_batch_size=%d",
                    batch_size,
                    min_batch_size,
                )
                return min_batch_size
            reduced = max(batch_size // BATCH_SIZE_HALVING_FACTOR, min_batch_size)
            logger.warning("OOM at batch_size=%d; retrying at %d", batch_size, reduced)
            batch_size = reduced
            continue
        logger.info("selected safe batch_size=%d", batch_size)
        return batch_size
