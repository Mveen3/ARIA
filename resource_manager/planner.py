"""Resource Manager orchestrator.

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
from .features import FeatureInputs, resolve_features
from .memory import kv_budget_bytes, resolve_budget
from .models import (
    PLAN_SCHEMA_VERSION,
    ProvisioningPlan,
    SessionPlan,
)
from .provisioning import resolve_provisioning_plan
from .session import (
    resolve_routing,
    resolve_threads,
    select_context,
    select_generation,
)

# The tier used as the speculative-decoding draft model: small enough to verify
# cheaply, same tokenizer family as every other tier in the manifest.
DRAFT_TIER = "XS"


def _measured_gates(record: CalibrationRecord, tier: str) -> dict[str, bool]:
    """Measured feature decisions for this host, or {} if never tuned.

    Imported lazily: ``benchmark`` depends on the planner, so a module-level
    import here would be circular. An untuned host simply falls back to the
    class gates alone.
    """
    try:
        from benchmark import load_decisions

        return load_decisions(record.profile_fingerprint, tier=tier)
    except Exception:
        return {}


def _current_available_bytes(profile: CapabilityProfile) -> int:
    """Read current available RAM; the Session Plan floats with real load."""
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
    """Resolve (and persist) the pinned Provisioning Plan."""
    config = config or default_config()
    profile = profile or profile_host()
    record = record or calibrate_host(run_sustained_load=False, profile=profile)
    plan, _warnings = resolve_provisioning_plan(
        config, record.finalized_capability_class,
        reprovision=reprovision, persist=persist,
    )
    return plan


def _feature_inputs(
    config: ResourceConfig,
    record: CalibrationRecord,
    budget,
    generation,
    capability_class: str,
    measured: dict[str, bool],
    *,
    retrieval_available: bool,
) -> FeatureInputs:
    """Gather the concrete facts the feature resolver decides from."""
    from inference.manifest import entry_for_reranker, entry_for_tier

    entry = entry_for_tier(generation.tier)
    draft = entry_for_tier(DRAFT_TIER)
    reranker = entry_for_reranker(config.reranker_model_id)
    measured_decode = next(
        (t.est_decode_tok_s for t in record.tier_estimates
         if t.tier == generation.tier and t.measured), None)
    return FeatureInputs(
        capability_class=capability_class,
        decode_tok_s=measured_decode or generation.est_decode_tok_s,
        generation_budget_bytes=budget.generation_bytes,
        encoder_budget_bytes=budget.encoder_bytes,
        model_bytes=entry.size_bytes if entry else 0,
        draft_bytes=draft.size_bytes if (draft and draft.tier != generation.tier) else 0,
        reranker_bytes=reranker.size_bytes if reranker else 0,
        has_adapter=False,
        retrieval_available=retrieval_available,
        measured=measured,
    )


def plan_session(
    config: ResourceConfig | None = None,
    profile: CapabilityProfile | None = None,
    record: CalibrationRecord | None = None,
    *,
    available_bytes_override: int | None = None,
    provisioning_plan: ProvisioningPlan | None = None,
    persist_provisioning: bool = True,
    setup_state=None,
    accelerator_survey=None,
    retrieval_available: bool = True,
    max_tier: str | None = None,
    prefer: str | None = None,
) -> SessionPlan:
    """Resolve the floating Session Plan: budget, tier, context, device, features.

    Profiles and calibrates the host if those were not supplied. Calibration here
    skips the sustained-load probe so startup stays fast; setup passes a fully
    measured record.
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

    # Resolve the fractional budget against current available RAM.
    available = (
        available_bytes_override
        if available_bytes_override is not None
        else _current_available_bytes(profile)
    )
    budget = resolve_budget(profile, config, available_bytes_override=available)

    # ``max_tier`` is the user's quality/speed answer from setup, stored in the
    # setup state so every later run resolves the same model. It is a ceiling,
    # never a floor: a tier that does not fit is still stepped down from.
    if max_tier is None and setup_state is not None:
        max_tier = getattr(setup_state, "model_tier", None) or None

    # What the GPU can hold does not depend on which model we pick, so it is
    # resolved first and handed to the tier chooser. With neither a recorded
    # setup nor a supplied survey we have to probe: skipping it silently drops
    # the device ceiling, and the tier chooser then picks the largest model RAM
    # allows — a 7B on a 4 GiB card.
    from inference.devices import generation_capacity_bytes, preferred_device

    if setup_state is None and accelerator_survey is None:
        from profiler.accelerator import survey_accelerators

        accelerator_survey = survey_accelerators()
    device = preferred_device(state=setup_state, survey=accelerator_survey)
    capacity = generation_capacity_bytes(device)
    if prefer is None:
        prefer = (getattr(setup_state, "answers", {}) or {}).get("model", "balanced")

    generation = select_generation(record, budget, config, capability_class,
                                   max_tier=max_tier, prefer=prefer,
                                   device_capacity_bytes=capacity)
    # Device first: it decides how much room the KV cache actually has. Choosing
    # a context from system RAM and only then discovering which GPU it lands on
    # is how a context gets picked that the card cannot hold.
    def route(tier):
        return resolve_routing(tier, config=config,
                               ram_kv_budget_bytes=kv_budget_bytes(budget, config.kv_margin),
                               state=setup_state, survey=accelerator_survey)

    routing = route(generation.tier)

    def choose_window(tier, placement):
        return select_context(tier, record, budget, config, capability_class,
                              max_context_cap=placement.context_length or None,
                              device_kv_budget_bytes=placement.kv_budget_bytes)

    def smaller_window(tier):
        nonlocal routing
        routing = route(tier)
        return choose_window(tier, routing)

    def feature_gates():
        return resolve_features(config, _feature_inputs(
            config, record, budget, generation, capability_class, _measured_gates(record, generation.tier),
            retrieval_available=retrieval_available))

    context = choose_window(generation.tier, routing)
    features = feature_gates()
    generation, context, features, trace = apply_ladder(
        record, budget, config, capability_class, generation, context, features,
        context_for_tier=smaller_window)
    if trace:
        features = feature_gates()
    if setup_state and getattr(setup_state, "answers", {}).get("reranker") == "no":
        from dataclasses import replace
        features = replace(features, reranking=False,
                           reasons={**features.reasons, "reranking": "Cross-encoder declined during setup."})
    threads = resolve_threads(profile, config)

    # Record soft (SLO) degradation as explainable warnings (not ladder steps).
    degraded = bool(trace)
    if not generation.meets_decode_slo:
        degraded = True
        warnings.append(
            f"Tier '{generation.tier}' decode ({generation.est_decode_tok_s} tok/s) is "
            f"below the {capability_class} target — answers will stream slowly."
        )
    if not context.meets_ttft_slo:
        degraded = True
        warnings.append(
            f"Context {context.context_length} exceeds the {capability_class} "
            "time-to-first-token budget at the estimated prefill rate."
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
