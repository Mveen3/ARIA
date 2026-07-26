"""Sustained memory-bandwidth micro-probe (Architecture §10, memory-bandwidth rule).

Why this exists: on integrated-memory laptops the decode phase of LLM inference
is *bandwidth-bound*, not compute-bound (§15, decode routing). So the single
most decision-relevant hardware number is how fast this host can stream memory —
and the spec insists it be *measured directly*, never taken from a spec sheet.

How it is measured without heavy dependencies:

  * Primary method ``bytearray-memcpy``: CPython's ``dst[:] = src`` on a
    ``bytearray`` is a C-level ``memcpy``. Copying a buffer that is much larger
    than the last-level cache forces real DRAM traffic. We time many such copies
    over large buffers and report the effective streamed bandwidth (read+write).
  * Optional method ``numpy-triad``: if numpy is installed we additionally run a
    STREAM-style triad (``a = b + s*c``) which touches three arrays and tends to
    reflect sustained bandwidth a little more faithfully; we report whichever
    method ran, labelled honestly.

The probe is single-threaded and conservative: it will typically read *below*
the platform's theoretical multi-channel peak. That is intentional and honest —
the Calibration Subsystem (Phase 2) refines this with real inference workloads.
The number here is a floor/`proxy`, clearly labelled with a confidence level.
"""

from __future__ import annotations

import time

import psutil

from .models import BandwidthMeasurement
from .util import GIB, MIB

# Buffer must comfortably exceed the LLC (tens of MB on target CPUs) so we are
# measuring DRAM, not cache. 128 MiB per buffer is a good default; we shrink it
# on memory-constrained hosts and lower the confidence accordingly.
_TARGET_BUFFER_BYTES = 128 * MIB
_MIN_BUFFER_BYTES = 16 * MIB
# Aim for a probe that runs long enough to be stable but stays sub-second.
_MIN_TOTAL_SECONDS = 0.15
_MAX_ITERS = 400
_REPEATS = 3  # take the best (least-noisy) of a few timed runs


def _choose_buffer_bytes() -> tuple[int, str]:
    """Pick a buffer size that fits comfortably in available RAM."""
    available = psutil.virtual_memory().available
    # Never use more than ~5% of available memory for the two buffers combined.
    budget = int(available * 0.05)
    size = min(_TARGET_BUFFER_BYTES, max(_MIN_BUFFER_BYTES, budget // 2))
    confidence = "moderate"
    if size < _TARGET_BUFFER_BYTES:
        confidence = "low"
    return size, confidence


def _time_bytearray_copy(size: int) -> float | None:
    """Return best GiB/s over a few runs of large bytearray memcpy, or None."""
    try:
        src = bytearray(size)
        dst = bytearray(size)
    except (MemoryError, OverflowError):
        return None

    # Touch pages so we time steady-state copies, not first-touch page faults.
    src[0] = 1
    dst[:] = src

    # Calibrate iteration count to hit the minimum probe duration.
    t0 = time.perf_counter()
    dst[:] = src
    single = max(time.perf_counter() - t0, 1e-9)
    iters = min(_MAX_ITERS, max(4, int(_MIN_TOTAL_SECONDS / single)))

    best_gibs = 0.0
    for _ in range(_REPEATS):
        start = time.perf_counter()
        for _ in range(iters):
            dst[:] = src  # C-level memcpy of `size` bytes
        elapsed = time.perf_counter() - start
        if elapsed <= 0:
            continue
        # A copy streams `size` bytes read + `size` bytes written per iteration.
        moved = 2 * size * iters
        gibs = (moved / elapsed) / GIB
        best_gibs = max(best_gibs, gibs)
    return best_gibs or None


def _time_numpy_triad(size: int) -> float | None:
    """STREAM triad a = b + s*c via numpy, if available. Returns GiB/s or None.

    Correctness detail that matters: every working array — including the
    ``tmp`` that holds ``s*c`` — is allocated ONCE and pre-faulted. A naive
    ``np.add(b, s * c, out=a)`` allocates a fresh temporary on every iteration,
    so it times page-faults and the allocator rather than memory bandwidth and
    under-reports by nearly an order of magnitude. We instead do the triad in
    two steps against pre-allocated buffers and calibrate the iteration count,
    exactly as the memcpy path does.
    """
    try:
        import numpy as np  # noqa: PLC0415
    except Exception:
        return None
    try:
        n = size // 8  # float64 elements
        a = np.zeros(n, dtype=np.float64)
        b = np.ones(n, dtype=np.float64)
        c = np.full(n, 2.0, dtype=np.float64)
        tmp = np.empty(n, dtype=np.float64)  # pre-allocated, pre-faulted below
        s = 3.0
        # Warm-up (also first-touches `tmp` and `a` so later timing is steady).
        np.multiply(c, s, out=tmp)
        np.add(b, tmp, out=a)
    except (MemoryError, ValueError):
        return None

    # Bytes moved per iteration through the memory controller:
    #   multiply(c,s->tmp): read c + write tmp        = 2 arrays
    #   add(b,tmp->a):      read b + read tmp + write a = 3 arrays
    # Total 5 array-passes of n float64 (buffers >> LLC, so this is real DRAM).
    bytes_per_iter = 5 * n * 8

    def _one_triad() -> None:
        np.multiply(c, s, out=tmp)
        np.add(b, tmp, out=a)

    t0 = time.perf_counter()
    _one_triad()
    single = max(time.perf_counter() - t0, 1e-9)
    iters = min(_MAX_ITERS, max(4, int(_MIN_TOTAL_SECONDS / single)))

    best_gibs = 0.0
    for _ in range(_REPEATS):
        start = time.perf_counter()
        for _ in range(iters):
            _one_triad()
        elapsed = time.perf_counter() - start
        if elapsed <= 0:
            continue
        gibs = (bytes_per_iter * iters / elapsed) / GIB
        best_gibs = max(best_gibs, gibs)
    return best_gibs or None


def probe_bandwidth() -> BandwidthMeasurement:
    """Run the bandwidth micro-probe and return a labelled measurement.

    Both the memcpy and (optional) numpy-triad paths are single-threaded,
    conservative *lower-bound proxies* for true bandwidth. We run whichever are
    available and report the **higher** of the two: a faster reading means that
    method streamed memory more efficiently, so it is the better estimate — and
    it guarantees that having numpy installed can only improve the figure, never
    degrade it (a naive "prefer triad" policy could report a slower number).
    """
    size, base_confidence = _choose_buffer_bytes()

    results: dict[str, float] = {}
    copy_gibs = _time_bytearray_copy(size)
    if copy_gibs is not None:
        results["bytearray-memcpy"] = copy_gibs
    triad_gibs = _time_numpy_triad(size)
    if triad_gibs is not None:
        results["numpy-triad"] = triad_gibs

    if not results:
        return BandwidthMeasurement(
            measured=False,
            gib_per_s=None,
            method="unavailable",
            confidence="none",
            note="Could not allocate probe buffers; bandwidth not measured.",
        )

    best_method = max(results, key=results.get)
    best_value = results[best_method]
    methods_ran = "+".join(sorted(results))
    return BandwidthMeasurement(
        measured=True,
        gib_per_s=round(best_value, 1),
        method=best_method,
        confidence=base_confidence,
        note=(
            f"Best of [{methods_ran}] over {size // MIB} MiB buffers, "
            "single-threaded. Sustained lower-bound proxy; Calibration "
            "(Phase 2) refines it with real inference workloads."
        ),
    )
