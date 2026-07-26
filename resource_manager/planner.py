"""Resource Manager orchestrator (Architecture §12–§17, Build Order Phase 3).

Composes the fractional memory math, session resolution, degradation ladder, and
provisioning plan into the two concrete plans the rest of ARIA consumes. Like the
Profiler/Calibrator orchestrators, the policy lives in focused modules; this file
only sequences them and assembles the immutable plans.
"""

from __future__ import annotations

from datetime import datetime, timezone

from calibration import calibrate_host
from calibration.models import CalibrationRecord
from profiler import profile_host
from profiler.models import CapabilityProfile

from .config import ResourceConfig, default_config
from .degradation import apply_ladder
from .memory import resolve_budget
from .models import (
    PLAN_SCHEMA_VERSION,
    ProvisioningPlan,
    SessionPlan,
)
from .provisioning import resolve_provisioning_plan
from .session import (
    resolve_features,
    resolve_routing,
    resolve_threads,
    select_context,
    select_generation,
)


def _measured_gates(record: CalibrationRecord) -> dict[str, bool]:
    """Phase-8 measured feature decisions for this host, or {} if never tuned.

    Imported lazily: ``benchmark`` depends on the planner, so a module-level
    import here would be circular. An untuned host simply falls back to the
    class gates alone.
    """
    try:
        from benchmark import load_decisions

        return load_decisions(record.profile_fingerprint)
    except Exception:
        return {}


def _current_available_bytes(profile: CapabilityProfile) -> int:
    """Read current available RAM (the Session Plan floats with real load, §14)."""
    try:
        import psutil

        return psutil.virtual_memory().available
    except Exception:
        return profile.memory.available_bytes


def plan_provisioning(
    config: ResourceConfig | None = None,
    profile: CapabilityProfile | None = None,
    record: CalibrationRecord | None = None,
    *,
    reprovision: bool = False,
    persist: bool = True,
) -> ProvisioningPlan:
    """Resolve (and persist) the pinned Provisioning Plan (§13)."""
    config = config or default_config()
    profile = profile or profile_host()
    record = record or calibrate_host(run_sustained_load=False, profile=profile)
    plan, _warnings = resolve_provisioning_plan(
        config, record.finalized_capability_class,
        reprovision=reprovision, persist=persist,
    )
    return plan


def plan_session(
    config: ResourceConfig | None = None,
    profile: CapabilityProfile | None = None,
    record: CalibrationRecord | None = None,
    *,
    available_bytes_override: int | None = None,
    provisioning_plan: ProvisioningPlan | None = None,
    persist_provisioning: bool = True,
) -> SessionPlan:
    """Resolve the floating Session Plan (§13, §15, §17).

    Runs Phase 1 (profile) and Phase 2 (calibration) if not supplied. The
    calibration here skips the sustained-load probe by default so planning stays
    fast; pass a pre-measured ``record`` to use a full one.
    """
    config = config or default_config()
    profile = profile or profile_host()
    record = record or calibrate_host(run_sustained_load=False, profile=profile)
    capability_class = record.finalized_capability_class

    warnings: list[str] = []

    # The session assumes a pinned provisioning plan (for its version stamp).
    if provisioning_plan is None:
        provisioning_plan, prov_warnings = resolve_provisioning_plan(
            config, capability_class, persist=persist_provisioning)
        warnings.extend(prov_warnings)

    # §14 — resolve the fractional budget against current available RAM.
    available = (
        available_bytes_override
        if available_bytes_override is not None
        else _current_available_bytes(profile)
    )
    budget = resolve_budget(profile, config, available_bytes_override=available)

    # §15 — initial session resolution. Feature gates additionally consult the
    # Phase-8 tuning report: an extension is on only if it also won here (§32).
    measured = _measured_gates(record)
    generation = select_generation(record, budget, config, capability_class)
    features = resolve_features(config, capability_class, measured)
    context = select_context(generation.tier, record, budget, config, capability_class)
    routing = resolve_routing(profile, measured.get("igpu_offload"))
    threads = resolve_threads(profile, config)

    # §16 — degrade until the plan hard-fits (memory). Raises if minimal fails.
    generation, context, features, trace = apply_ladder(
        record, budget, config, capability_class, generation, context, features)

    # Record soft (SLO) degradation as explainable warnings (not ladder steps).
    degraded = bool(trace)
    if not generation.meets_decode_slo:
        degraded = True
        warnings.append(
            f"Selected tier '{generation.tier}' estimated decode "
            f"({generation.est_decode_tok_s} tok/s) is below the {capability_class} "
            "decode SLO — a degraded (slower) session (estimate; Phase 4 re-measures)."
        )
    if not context.meets_ttft_slo:
        degraded = True
        warnings.append(
            f"Context {context.context_length} exceeds the {capability_class} TTFT "
            "budget under the CPU-only prefill estimate; TTFT SLO not met. This is "
            "driven by the pessimistic Phase-2 prefill roofline and will be "
            "re-evaluated with measured prefill in Phase 4."
        )

    warnings.append(
        "Generation model_file is a placeholder: the concrete GGUF is resolved and "
        "integrity-verified by the Model Registry in Phase 4. KV-cache footprint "
        "uses representative model architecture until then."
    )

    return SessionPlan(
        schema_version=PLAN_SCHEMA_VERSION,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        provisioning_plan_version=provisioning_plan.plan_version,
        capability_class=capability_class,
        budget=budget,
        generation=generation,
        context=context,
        thread_count=threads,
        routing=routing,
        features=features,
        degraded=degraded,
        degradation_trace=trace,
        warnings=tuple(warnings),
    )
