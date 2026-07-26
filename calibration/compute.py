"""Peak CPU compute-throughput probe (Architecture §10).

Prefill (prompt processing) is compute-bound, so time-to-first-token depends on
raw FLOP throughput, not memory bandwidth (§15). We measure it with a dense
matrix multiply — the same GEMM shape that dominates transformer prefill — using
numpy's BLAS backend, which is exactly the kind of optimized kernel a real
inference backend would use.

FLOPs for an N×N × N×N matmul are 2·N³. We time a warm run and report GFLOP/s.
This characterizes the host's compute ceiling; the roofline estimator turns it
into an approximate prefill token rate.
"""

from __future__ import annotations

import time

from .models import ComputeResult

_N = 2048          # matrix dimension; ~17.2 GFLOP per matmul, fits in cache-friendly RAM
_REPEATS = 3


def probe_peak_compute() -> ComputeResult:
    try:
        import numpy as np
    except Exception:
        return ComputeResult(
            measured=False,
            peak_gflop_per_s=None,
            dtype="",
            method="unavailable",
            note="numpy not available; compute throughput not measured.",
        )

    try:
        # float32 mirrors the precision inference GEMMs typically run at and is
        # the faster BLAS path.
        a = np.random.rand(_N, _N).astype(np.float32)
        b = np.random.rand(_N, _N).astype(np.float32)
        c = a @ b  # warm-up: lets BLAS spin up its thread pool
    except (MemoryError, ValueError):
        return ComputeResult(
            measured=False,
            peak_gflop_per_s=None,
            dtype="float32",
            method="unavailable",
            note="Could not allocate matmul operands.",
        )

    flops = 2.0 * (_N ** 3)
    best_gflops = 0.0
    for _ in range(_REPEATS):
        start = time.perf_counter()
        c = a @ b
        elapsed = time.perf_counter() - start
        if elapsed > 0:
            best_gflops = max(best_gflops, (flops / elapsed) / 1e9)
    # Touch c so the optimizer cannot elide the multiply.
    _ = float(c[0, 0])

    return ComputeResult(
        measured=True,
        peak_gflop_per_s=round(best_gflops, 1),
        dtype="float32",
        method=f"numpy-blas-gemm-{_N}",
        note=(
            f"Peak of {_REPEATS} warm {_N}×{_N} float32 matmuls via numpy BLAS "
            "(BLAS-parallel across cores). Compute ceiling for prefill estimates."
        ),
    )
