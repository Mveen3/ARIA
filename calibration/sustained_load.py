"""Sustained-load probe — the centerpiece of Phase 2 (Architecture §10, §6).

Peak throughput is a lie on a thin-and-light laptop: the first few seconds run at
boost clocks, then the chip heats up and throttles. The spec is explicit that
reported throughput must reflect *sustained* performance "after thermal steady
state" (§6), and that the Calibration Record carries a *sustained-vs-peak ratio*
(§11). This probe produces exactly that.

Method: run a heavy, all-core BLAS matmul in a tight loop for a configurable
duration. Every iteration we record instantaneous GFLOP/s plus the hottest
thermal-zone temperature and the current CPU frequency. From the time series we
extract:

  * **peak**      — best throughput early in the run (cold / boosting),
  * **sustained** — median throughput over the final window (steady state),
  * **ratio**     — sustained / peak (the key number the Resource Manager uses),
  * **throttling_observed** — whether throughput decayed while temperature rose
    or frequency dropped.

The default duration is deliberately short; a longer run (``--duration 60``)
reaches steady state more convincingly on a laptop. The probe pegs all cores, so
it is opt-in and clearly announced by the CLI.
"""

from __future__ import annotations

import statistics
import time

from .models import SustainedLoadResult, ThroughputSample
from .sensors import read_cpu_freq_mhz, read_max_temp_c

# Matmul size for the load loop: large enough to be all-core heavy, small enough
# that each iteration is short (~tens of ms) so we get many time samples.
_N = 1536
_MAX_STORED_SAMPLES = 40    # downsample the stored series to keep the record compact


def probe_sustained_load(duration_s: float = 30.0) -> SustainedLoadResult:
    try:
        import numpy as np
    except Exception:
        return SustainedLoadResult(
            measured=False,
            duration_s=0.0,
            peak_gflop_s=None,
            sustained_gflop_s=None,
            sustained_to_peak_ratio=None,
            throttling_observed=False,
            temp_start_c=None,
            temp_max_c=None,
            freq_start_mhz=None,
            freq_end_mhz=None,
            reached_steady_state=False,
            note="numpy not available; sustained-load probe skipped.",
        )

    try:
        a = np.random.rand(_N, _N).astype(np.float32)
        b = np.random.rand(_N, _N).astype(np.float32)
        c = a @ b  # warm-up
    except (MemoryError, ValueError):
        return SustainedLoadResult(
            measured=False,
            duration_s=0.0,
            peak_gflop_s=None,
            sustained_gflop_s=None,
            sustained_to_peak_ratio=None,
            throttling_observed=False,
            temp_start_c=None,
            temp_max_c=None,
            freq_start_mhz=None,
            freq_end_mhz=None,
            reached_steady_state=False,
            note="Could not allocate load operands.",
        )

    flops = 2.0 * (_N ** 3)
    temp_start = read_max_temp_c()
    freq_start = read_cpu_freq_mhz()

    samples: list[ThroughputSample] = []
    t_start = time.perf_counter()
    deadline = t_start + max(1.0, duration_s)

    while time.perf_counter() < deadline:
        it0 = time.perf_counter()
        c = a @ b
        _ = float(c[0, 0])            # prevent elision
        it_elapsed = time.perf_counter() - it0
        if it_elapsed <= 0:
            continue
        gflops = (flops / it_elapsed) / 1e9
        samples.append(
            ThroughputSample(
                t_s=round(it0 - t_start, 3),
                gflop_s=round(gflops, 1),
                temp_c=read_max_temp_c(),
                freq_mhz=read_cpu_freq_mhz(),
            )
        )

    total = time.perf_counter() - t_start
    temp_end = read_max_temp_c()
    freq_end = read_cpu_freq_mhz()

    if len(samples) < 3:
        return SustainedLoadResult(
            measured=False,
            duration_s=round(total, 2),
            peak_gflop_s=None,
            sustained_gflop_s=None,
            sustained_to_peak_ratio=None,
            throttling_observed=False,
            temp_start_c=temp_start,
            temp_max_c=temp_end,
            freq_start_mhz=freq_start,
            freq_end_mhz=freq_end,
            reached_steady_state=False,
            note="Too few samples to characterize sustained load (increase --duration).",
        )

    values = [s.gflop_s for s in samples]
    # Peak = best of the early (cold/boost) window; sustained = median of the
    # final window (steady state).
    early_window = max(1, len(values) // 5)
    final_window = max(1, len(values) // 4)
    peak = max(values[:early_window] or values)
    sustained = statistics.median(values[-final_window:])
    ratio = (sustained / peak) if peak > 0 else None

    temps = [s.temp_c for s in samples if s.temp_c is not None]
    temp_max = max(temps) if temps else temp_end
    temp_rose = bool(temps) and temp_start is not None and (temp_max - temp_start) >= 3.0
    freq_dropped = (
        freq_start is not None and freq_end is not None and freq_end < freq_start * 0.95
    )
    throttling = bool(ratio is not None and ratio < 0.90 and (temp_rose or freq_dropped))

    # Heuristic steady-state check: throughput variance over the final window is
    # small relative to its level.
    final_vals = values[-final_window:]
    reached_steady = (
        len(final_vals) >= 2
        and statistics.pstdev(final_vals) <= 0.05 * (statistics.mean(final_vals) or 1.0)
    )

    note_parts = [
        f"{len(samples)} samples over {total:.1f}s; "
        f"peak {peak:.0f} → sustained {sustained:.0f} GFLOP/s (ratio {ratio:.2f})."
    ]
    if throttling:
        note_parts.append("Thermal throttling observed (throughput fell as temp/freq changed).")
    elif ratio is not None and ratio >= 0.95:
        note_parts.append("Little to no throttling in this window.")
    if not reached_steady:
        note_parts.append("Steady state not clearly reached — a longer --duration is advised.")

    return SustainedLoadResult(
        measured=True,
        duration_s=round(total, 2),
        peak_gflop_s=round(peak, 1),
        sustained_gflop_s=round(sustained, 1),
        sustained_to_peak_ratio=round(ratio, 3) if ratio is not None else None,
        throttling_observed=throttling,
        temp_start_c=temp_start,
        temp_max_c=temp_max,
        freq_start_mhz=freq_start,
        freq_end_mhz=freq_end,
        reached_steady_state=reached_steady,
        samples=_downsample(samples),
        note=" ".join(note_parts),
    )


def _downsample(samples: list[ThroughputSample]) -> tuple[ThroughputSample, ...]:
    """Keep at most _MAX_STORED_SAMPLES evenly-spaced points for the record."""
    if len(samples) <= _MAX_STORED_SAMPLES:
        return tuple(samples)
    step = len(samples) / _MAX_STORED_SAMPLES
    return tuple(samples[int(i * step)] for i in range(_MAX_STORED_SAMPLES))
