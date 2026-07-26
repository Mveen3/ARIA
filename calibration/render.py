"""Human-readable rendering of a Calibration Record (dev/operator view).

The JSON form is the machine contract; this is for a person reading a terminal.
Dependency-free, like the Profiler's renderer.
"""

from __future__ import annotations

from .models import CalibrationRecord


def _line(label: str, value: str, width: int = 28) -> str:
    return f"  {label:<{width}} {value}"


def _f(x, unit: str = "", nd: int = 1) -> str:
    if x is None:
        return "—"
    return f"{x:.{nd}f}{unit}"


def render_text(rec: CalibrationRecord) -> str:
    out: list[str] = []
    add = out.append

    add("=" * 70)
    add(" ARIA — Host Calibration Record (Phase 2: Calibration Subsystem)")
    add("=" * 70)
    add(_line("Schema", rec.schema_version))
    add(_line("Generated (UTC)", rec.generated_at))
    add(_line("Profile fingerprint", rec.profile_fingerprint))
    add(_line("Source", "cache" if rec.from_cache else "fresh measurement"))
    add(_line("Finalized class", rec.finalized_capability_class
              + f"   (provisional was {rec.provisional_class_from_profile})"))
    add(_line("  rationale", rec.class_rationale, width=12))
    add("")

    ps = rec.profile_summary
    add("HOST")
    add(_line("CPU", str(ps.get("cpu_model", "?"))))
    add(_line("Cores", f"{ps.get('physical_cores')} physical / {ps.get('logical_cores')} logical"))
    add(_line("RAM", f"{ps.get('ram_total_gib')} GiB"))
    add("")

    add("MEASURED HOST LIMITS")
    bw = rec.bandwidth
    if bw.measured:
        add(_line("Memory bandwidth",
                  f"{_f(bw.sustained_gib_per_s,' GiB/s')} sustained "
                  f"({bw.threads_used} threads, {bw.method})"))
    else:
        add(_line("Memory bandwidth", "not measured"))
    cp = rec.compute
    if cp.measured:
        add(_line("Compute (peak)", f"{_f(cp.peak_gflop_per_s,' GFLOP/s')} [{cp.dtype}, {cp.method}]"))
    else:
        add(_line("Compute (peak)", "not measured"))

    sl = rec.sustained_load
    add("")
    add("SUSTAINED-LOAD PROBE (thermal steady state)")
    if sl.measured:
        add(_line("Duration", f"{_f(sl.duration_s,' s')}"))
        add(_line("Peak → sustained",
                  f"{_f(sl.peak_gflop_s,' GFLOP/s')} → {_f(sl.sustained_gflop_s,' GFLOP/s')}"))
        add(_line("Sustained/peak ratio", _f(sl.sustained_to_peak_ratio, nd=3)))
        add(_line("Throttling observed", "yes" if sl.throttling_observed else "no"))
        temp = f"{_f(sl.temp_start_c,'°C')} → max {_f(sl.temp_max_c,'°C')}"
        add(_line("Temperature", temp))
        add(_line("CPU freq start→end",
                  f"{_f(sl.freq_start_mhz,' MHz',0)} → {_f(sl.freq_end_mhz,' MHz',0)}"))
        add(_line("Reached steady state", "yes" if sl.reached_steady_state else "no"))
    else:
        add(_line("Status", f"not run — {sl.note}"))
    add("")

    add("PER-TIER THROUGHPUT (roofline ESTIMATES — not measured; see warnings)")
    ba = rec.budget_assumptions
    add(_line("  Generation budget", f"{ba.generation_budget_gib} GiB "
             f"(RAM {ba.ram_total_gib} − reserve {ba.reserve_gib}, ×0.60; safety ×{ba.safety_factor})"))
    add(f"  {'tier':<5} {'params':>7} {'quant':>7} {'fits':>5} "
        f"{'decode':>10} {'prefill':>9} {'TTFT@2k':>9} {'meets':>6}")
    for t in rec.tier_estimates:
        fits = "yes" if t.fits_generation_budget else "no"
        add(f"  {t.tier:<5} {t.params_b:>6.1f}B {t.quantized_gib:>6.1f}G {fits:>5} "
            f"{_f(t.est_decode_tok_s,' t/s'):>10} {_f(t.est_prefill_tok_s,' t/s'):>9} "
            f"{_f(t.est_ttft_s,' s',1):>9} {str(t.meets_class_decode_slo or '—'):>6}")
    add("  (decode = memory-bound roofline; prefill/TTFT = CPU-only worst case, improves w/ iGPU)")
    add("")

    add("NOT YET CALIBRATABLE")
    add(_line("Encoder throughput", "pending Phase 5 (Knowledge & Retrieval)"))
    add(_line("Index-search latency", "pending Phase 5"))
    add("")

    if rec.warnings:
        add("NOTES & WARNINGS")
        for w in rec.warnings:
            add(f"  • {w}")
        add("")

    add("=" * 70)
    return "\n".join(out)
