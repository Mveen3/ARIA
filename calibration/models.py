"""Calibration Record data model (Architecture §11).

Same invariant as the Capability Profile: **immutable once produced**, enforced
structurally with ``frozen=True`` dataclasses and ``tuple`` collections. The
whole tree is plain, JSON-serializable data — it is the contract the Resource
Manager (Phase 3) consumes, and it is what gets cached to disk between runs.

Every performance figure carries a ``measured`` flag. In Phase 2 the host-level
probes (bandwidth, compute, sustained-load) are genuinely *measured*, while the
per-tier decode/prefill numbers are *estimated* from a roofline model
(``measured=False``) because no inference backend exists yet. Downstream code can
therefore tell ground truth from estimate and treat them accordingly.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "calibration.v1"


@dataclass(frozen=True)
class ThroughputSample:
    """One time-point of the sustained-load probe."""

    t_s: float                 # seconds since probe start
    gflop_s: float             # instantaneous compute throughput
    temp_c: float | None       # hottest thermal-zone reading at this instant
    freq_mhz: float | None     # current CPU frequency


@dataclass(frozen=True)
class BandwidthResult:
    """Sustained memory-bandwidth measurement (multi-threaded, fuller than the
    Profiler's quick single-threaded proxy)."""

    measured: bool
    sustained_gib_per_s: float | None
    peak_gib_per_s: float | None
    threads_used: int
    method: str
    note: str = ""


@dataclass(frozen=True)
class ComputeResult:
    """Peak CPU compute throughput from a BLAS matmul micro-benchmark."""

    measured: bool
    peak_gflop_per_s: float | None
    dtype: str
    method: str
    note: str = ""


@dataclass(frozen=True)
class SustainedLoadResult:
    """The centerpiece of Phase 2 (§10, sustained-load probe).

    Runs a heavy compute+memory kernel long enough to approach thermal steady
    state, so the reported throughput reflects *sustained* rather than *peak*
    performance. The ``sustained_to_peak_ratio`` is the single most important
    output: it tells the Resource Manager how much a cold-start number will decay
    under a real, long generation.
    """

    measured: bool
    duration_s: float
    peak_gflop_s: float | None
    sustained_gflop_s: float | None
    sustained_to_peak_ratio: float | None
    throttling_observed: bool
    temp_start_c: float | None
    temp_max_c: float | None
    freq_start_mhz: float | None
    freq_end_mhz: float | None
    reached_steady_state: bool
    samples: tuple[ThroughputSample, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class TierEstimate:
    """Roofline estimate for one model tier (§15 tier table).

    ``measured`` is False in Phase 2: these are derived from the measured host
    limits, not from running a model. ``meets_class_decode_slo`` records the
    highest Capability Class whose decode SLO (§6) the estimate satisfies.
    """

    tier: str
    params_b: float
    quantized_gib: float
    fits_generation_budget: bool
    est_decode_tok_s: float | None
    est_prefill_tok_s: float | None
    est_ttft_s: float | None                # at the representative context (see roofline)
    meets_class_decode_slo: str | None
    measured: bool
    method: str
    note: str = ""


@dataclass(frozen=True)
class BudgetAssumptions:
    """The simplified memory math used to decide which tiers 'fit' for the
    purpose of *classification only*. The authoritative budgeting is the Resource
    Manager's job (Phase 3, §14); this is a stable echo so the class is
    reproducible and explainable."""

    ram_total_gib: float
    reserve_gib: float
    assistant_budget_gib: float
    generation_budget_gib: float
    safety_factor: float


@dataclass(frozen=True)
class CalibrationRecord:
    """Immutable output of Calibration (§11), cached and consumed downstream."""

    schema_version: str
    generated_at: str                       # UTC ISO-8601
    profile_fingerprint: str                # ties this record to a host identity
    profile_summary: dict[str, Any]         # small echo for human context

    # --- Measured host limits -------------------------------------------------
    bandwidth: BandwidthResult
    compute: ComputeResult
    sustained_load: SustainedLoadResult

    # --- Estimated model-level throughput (roofline, pending Phase 4) ---------
    budget_assumptions: BudgetAssumptions
    tier_estimates: tuple[TierEstimate, ...]

    # --- Finalized classification (§6, §11) -----------------------------------
    provisional_class_from_profile: str
    finalized_capability_class: str
    class_rationale: str

    # --- Not calibratable yet (honest placeholders) ---------------------------
    encoder_calibrated: bool                 # pending Phase 5 (Knowledge & Retrieval)
    index_search_calibrated: bool            # pending Phase 5

    estimated: bool                          # True while any core figure is an estimate
    from_cache: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dict (tuples -> lists). JSON-safe."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CalibrationRecord":
        """Rebuild a record from its ``to_dict`` form (used for cache reloads)."""
        return cls(
            schema_version=d["schema_version"],
            generated_at=d["generated_at"],
            profile_fingerprint=d["profile_fingerprint"],
            profile_summary=d["profile_summary"],
            bandwidth=BandwidthResult(**d["bandwidth"]),
            compute=ComputeResult(**d["compute"]),
            sustained_load=SustainedLoadResult(
                **{k: v for k, v in d["sustained_load"].items() if k != "samples"},
                samples=tuple(ThroughputSample(**s) for s in d["sustained_load"]["samples"]),
            ),
            budget_assumptions=BudgetAssumptions(**d["budget_assumptions"]),
            tier_estimates=tuple(TierEstimate(**t) for t in d["tier_estimates"]),
            provisional_class_from_profile=d["provisional_class_from_profile"],
            finalized_capability_class=d["finalized_capability_class"],
            class_rationale=d["class_rationale"],
            encoder_calibrated=d["encoder_calibrated"],
            index_search_calibrated=d["index_search_calibrated"],
            estimated=d["estimated"],
            from_cache=d["from_cache"],
            warnings=tuple(d.get("warnings", ())),
        )
