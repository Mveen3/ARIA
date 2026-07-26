"""Calibration orchestrator (Architecture §10–§11, Build Order Phase 2).

Runs the measured host probes, derives roofline throughput estimates, finalizes
the Capability Class, assembles the immutable Calibration Record, and caches it.
Mirrors the Profiler's orchestrator in spirit: detection/measurement lives in
focused modules; this file only composes them and applies cross-cutting policy.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

from profiler import profile_host
from profiler.models import CapabilityProfile

from . import cache as cache_mod
from .bandwidth import probe_sustained_bandwidth
from .classify import finalize_class
from .compute import probe_peak_compute
from .models import (
    SCHEMA_VERSION,
    BudgetAssumptions,
    CalibrationRecord,
    SustainedLoadResult,
)
from .roofline import estimate_all_tiers
from .sustained_load import probe_sustained_load

GIB = 1024 ** 3

# Resource-Manager policy echoes (§14, §15) used ONLY to decide tier fit for
# classification. The authoritative budgeting lives in Phase 3.
_RESERVE_FLOOR_GIB = 4.0
_RESERVE_PCT = 0.25
_GENERATION_FRACTION = 0.60
_SAFETY_FACTOR = 1.25
_THREAD_PCT = 0.75


def _budget_assumptions(profile: CapabilityProfile) -> BudgetAssumptions:
    ram_gib = profile.memory.total_bytes / GIB
    reserve = max(_RESERVE_FLOOR_GIB, _RESERVE_PCT * ram_gib)
    assistant = max(0.0, ram_gib - reserve)
    generation = _GENERATION_FRACTION * assistant
    return BudgetAssumptions(
        ram_total_gib=round(ram_gib, 2),
        reserve_gib=round(reserve, 2),
        assistant_budget_gib=round(assistant, 2),
        generation_budget_gib=round(generation, 2),
        safety_factor=_SAFETY_FACTOR,
    )


def _thread_count(profile: CapabilityProfile) -> int:
    physical = profile.cpu.physical_cores or profile.cpu.logical_cores or 1
    threads = round(physical * _THREAD_PCT)
    return max(1, min(threads, max(1, physical - 1)))


def _profile_summary(profile: CapabilityProfile) -> dict:
    return {
        "cpu_model": profile.cpu.model,
        "physical_cores": profile.cpu.physical_cores,
        "logical_cores": profile.cpu.logical_cores,
        "ram_total_gib": round(profile.memory.total_bytes / GIB, 1),
        "integrated_gpu": (
            f"{profile.integrated_gpu.vendor} {profile.integrated_gpu.model}"
            if profile.integrated_gpu.present else "none"
        ),
        "provisional_class": profile.provisional_capability_class,
    }


def _skipped_sustained() -> SustainedLoadResult:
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
        note="Sustained-load probe skipped by request (--no-sustained).",
    )


def _collect_warnings(profile, bandwidth, compute, sustained, tier_estimates) -> tuple[str, ...]:
    warnings: list[str] = []
    warnings.append(
        "Per-tier decode/prefill figures are ROOFLINE ESTIMATES, not measured: "
        "no inference backend exists until Phase 4. They are derived from the "
        "measured host limits and will be replaced by real measurements on "
        "re-calibration after Phase 4."
    )
    if not bandwidth.measured:
        warnings.append("Memory bandwidth could not be measured; decode estimates unavailable.")
    if not compute.measured:
        warnings.append("Compute throughput could not be measured; prefill estimates unavailable.")
    if not sustained.measured:
        warnings.append(
            "Sustained-load probe did not run — sustained-vs-peak ratio is unknown, "
            "so thermal throttling was not accounted for in the class."
        )
    elif not sustained.reached_steady_state:
        warnings.append(
            "Sustained-load probe did not clearly reach thermal steady state; "
            "re-run with a longer --duration (e.g. 60) for a firmer sustained number."
        )
    if any(t.fits_generation_budget and (t.est_decode_tok_s or 0) < 4 for t in tier_estimates):
        warnings.append(
            "The largest fitting tier(s) may fall below the C0 decode floor (≥4 tok/s); "
            "the Resource Manager (Phase 3) would select a smaller tier."
        )
    warnings.append(
        "Encoder and index-search latency are not yet calibratable (Knowledge & "
        "Retrieval arrives in Phase 5); those fields are recorded as pending."
    )
    return tuple(warnings)


def calibrate_host(
    profile: CapabilityProfile | None = None,
    *,
    sustained_duration_s: float = 30.0,
    run_sustained_load: bool = True,
    use_cache: bool = True,
    refresh: bool = False,
) -> CalibrationRecord:
    """Calibrate the host and return an immutable Calibration Record.

    Args:
        profile: a Capability Profile (Phase 1). Detected fresh if omitted.
        sustained_duration_s: seconds for the sustained-load probe (longer =
            more likely to reach thermal steady state).
        run_sustained_load: run the all-core sustained probe (default True).
        use_cache: reuse a cached record for this host fingerprint if present.
        refresh: force a fresh calibration and overwrite any cache.
    """
    profile = profile or profile_host()
    fingerprint = cache_mod.profile_fingerprint(profile)

    if use_cache and not refresh:
        cached = cache_mod.load_cached(fingerprint)
        if cached is not None:
            record = CalibrationRecord.from_dict(cached)
            return dataclasses.replace(record, from_cache=True)

    budget = _budget_assumptions(profile)
    threads = _thread_count(profile)

    bandwidth = probe_sustained_bandwidth(threads)
    compute = probe_peak_compute()
    sustained = (
        probe_sustained_load(sustained_duration_s) if run_sustained_load else _skipped_sustained()
    )

    tier_estimates = estimate_all_tiers(
        sustained_bandwidth_gib_s=bandwidth.sustained_gib_per_s,
        peak_gflop_s=compute.peak_gflop_per_s,
        generation_budget_gib=budget.generation_budget_gib,
        safety_factor=budget.safety_factor,
    )

    finalized, provisional, rationale = finalize_class(profile, tier_estimates, sustained)
    warnings = _collect_warnings(profile, bandwidth, compute, sustained, tier_estimates)

    record = CalibrationRecord(
        schema_version=SCHEMA_VERSION,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        profile_fingerprint=fingerprint,
        profile_summary=_profile_summary(profile),
        bandwidth=bandwidth,
        compute=compute,
        sustained_load=sustained,
        budget_assumptions=budget,
        tier_estimates=tier_estimates,
        provisional_class_from_profile=provisional,
        finalized_capability_class=finalized,
        class_rationale=rationale,
        encoder_calibrated=False,
        index_search_calibrated=False,
        estimated=True,
        from_cache=False,
        warnings=warnings,
    )

    if use_cache:
        cache_mod.save_record(record.to_dict())

    return record
