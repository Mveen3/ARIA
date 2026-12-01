"""Sustained multi-threaded memory-bandwidth probe.

The Profiler ships a *quick, single-threaded* bandwidth proxy. Calibration needs
a fuller number: memory bandwidth on integrated-memory hosts is the hard ceiling
on decode throughput, and real inference saturates the controller with
many threads, not one. So here we run several worker threads, each streaming a
large buffer, and report the aggregate sustained bandwidth.

Why threads help despite Python's GIL: numpy's array copy releases the GIL for
the duration of the C-level ``memcpy``, so N threads copying N independent chunks
genuinely run in parallel and load multiple memory channels — which is what a
real workload does.

numpy is used when available (it is, in the ``aria`` env). Without it, we fall
back to a single-threaded ``bytearray`` memcpy and label the result accordingly.
"""

from __future__ import annotations

import threading
import time

from .models import BandwidthResult

GIB = 1024 ** 3
MIB = 1024 ** 2

_TARGET_TOTAL_BYTES = 512 * MIB    # total working set across all threads
_MIN_SECONDS = 0.4
_REPEATS = 3


def _available_bytes() -> int:
    try:
        import psutil

        return psutil.virtual_memory().available
    except Exception:
        return 2 * GIB


def _numpy_mt_bandwidth(threads: int) -> float | None:
    try:
        import numpy as np
    except Exception:
        return None

    # Size the total working set to the target, but never more than ~10% of
    # available RAM; split evenly across threads. Each thread gets its own
    # src/dst so there is no sharing or false contention.
    budget = min(_TARGET_TOTAL_BYTES, int(_available_bytes() * 0.10))
    per_thread = budget // (2 * max(threads, 1))  # source and destination share the budget
    if per_thread < MIB:
        return None
    n = per_thread // 8  # float64 elements per buffer

    try:
        srcs = [np.ones(n, dtype=np.float64) for _ in range(threads)]
        dsts = [np.empty(n, dtype=np.float64) for _ in range(threads)]
    except (MemoryError, ValueError):
        return None

    # Warm up / first-touch every page.
    for s, d in zip(srcs, dsts, strict=True):
        np.copyto(d, s)

    # Calibrate iteration count from a single copy so the timed region is
    # comfortably above the minimum duration.
    t0 = time.perf_counter()
    np.copyto(dsts[0], srcs[0])
    single = max(time.perf_counter() - t0, 1e-9)
    iters = max(4, int(_MIN_SECONDS / single / max(threads, 1)))

    def worker(idx: int) -> None:
        s, d = srcs[idx], dsts[idx]
        for _ in range(iters):
            np.copyto(d, s)  # releases the GIL during the C memcpy

    best_gibs = 0.0
    for _ in range(_REPEATS):
        workers = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
        start = time.perf_counter()
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        elapsed = time.perf_counter() - start
        if elapsed <= 0:
            continue
        moved = 2 * per_thread * iters * threads  # read + write, per thread
        best_gibs = max(best_gibs, (moved / elapsed) / GIB)
    return best_gibs or None


def _bytearray_bandwidth() -> float | None:
    """Single-threaded fallback when numpy is unavailable."""
    size = min(128 * MIB, max(16 * MIB, int(_available_bytes() * 0.05)))
    try:
        src = bytearray(size)
        dst = bytearray(size)
    except (MemoryError, OverflowError):
        return None
    src[0] = 1
    dst[:] = src
    t0 = time.perf_counter()
    dst[:] = src
    single = max(time.perf_counter() - t0, 1e-9)
    iters = max(4, int(_MIN_SECONDS / single))
    best = 0.0
    for _ in range(_REPEATS):
        start = time.perf_counter()
        for _ in range(iters):
            dst[:] = src
        elapsed = time.perf_counter() - start
        if elapsed > 0:
            best = max(best, (2 * size * iters / elapsed) / GIB)
    return best or None


def probe_sustained_bandwidth(threads: int) -> BandwidthResult:
    """Measure aggregate sustained memory bandwidth using ``threads`` workers."""
    threads = max(1, threads)
    mt = _numpy_mt_bandwidth(threads)
    if mt is not None:
        # Also grab a single-thread figure as an informal 'peak per stream' ref.
        st = _numpy_mt_bandwidth(1)
        return BandwidthResult(
            measured=True,
            sustained_gib_per_s=round(mt, 1),
            peak_gib_per_s=round(max(mt, st or 0.0), 1),
            threads_used=threads,
            method="numpy-mt-copy",
            note=(
                f"Aggregate of {threads} threads streaming independent buffers "
                "(numpy copy, GIL released). Sustained multi-channel estimate."
            ),
        )
    ba = _bytearray_bandwidth()
    if ba is not None:
        return BandwidthResult(
            measured=True,
            sustained_gib_per_s=round(ba, 1),
            peak_gib_per_s=round(ba, 1),
            threads_used=1,
            method="bytearray-memcpy-st",
            note="numpy unavailable; single-threaded fallback (undercounts multi-channel).",
        )
    return BandwidthResult(
        measured=False,
        sustained_gib_per_s=None,
        peak_gib_per_s=None,
        threads_used=0,
        method="unavailable",
        note="Could not allocate probe buffers; bandwidth not measured.",
    )
