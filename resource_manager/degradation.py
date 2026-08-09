"""Graceful degradation ladder (Architecture §16).

"When a plan does not fit … the Resource Manager steps down in this fixed order
and re-plans rather than failing." The eight rungs are fixed:

    1. Reduce context length by one step.
    2. Disable optional retrieval extensions (HyDE, multi-hop).
    3. Disable the cross-encoder reranker (bi-encoder only).
    4. Disable speculative decoding.
    5. Drop the generation model one tier.
    6. Route encoders to their smallest variant on CPU.
    7. Switch retrieval to memory-mapped-only (no resident cache).
    8. Minimal mode: smallest model, minimum context, exact-search retrieval,
       code-execution disabled.

The ladder is driven by the **hard memory-fit constraint** — the "degrade, never
crash" mandate. A missed latency target is recorded as ``degraded=True`` with a
reason but does not walk the ladder: stripping a working plan down over an
estimate would be wrong. The memory constraint is not an estimate, so it does.
"""

from __future__ import annotations

from calibration.models import CalibrationRecord

from .config import ResourceConfig
from .memory import MemoryBudget
from .models import (
    ContextChoice,
    DegradationStep,
    FeatureGates,
    GenerationChoice,
)
from .session import (
    context_fits_memory,
    select_context,
    select_generation,
)


def _hard_fits(generation: GenerationChoice, context: ContextChoice) -> bool:
    """The non-negotiable constraint: weights fit the generation budget and the
    KV cache for the chosen context fits the KV budget."""
    return generation.fits_generation_budget and context_fits_memory(context)


def _next_lower_context(current: int, allowed: tuple[int, ...]) -> int | None:
    lowers = sorted(c for c in allowed if c < current)
    return lowers[-1] if lowers else None


def _next_lower_tier(current: str, order: list[str]) -> str | None:
    if current in order:
        i = order.index(current)
        if i > 0:
            return order[i - 1]
    return None


class CannotFitError(RuntimeError):
    """Raised when even minimal mode cannot fit — ARIA must stop and report (§16)."""


def apply_ladder(
    record: CalibrationRecord,
    budget: MemoryBudget,
    config: ResourceConfig,
    capability_class: str,
    generation: GenerationChoice,
    context: ContextChoice,
    features: FeatureGates,
    device_kv_budget_bytes: int = 0,
) -> tuple[GenerationChoice, ContextChoice, FeatureGates, tuple[DegradationStep, ...]]:
    """Walk the ladder until the plan hard-fits (or raise CannotFitError).

    Returns the possibly-degraded (generation, context, features) plus the trace
    of steps applied. If the plan already fits, returns it unchanged with an
    empty trace.
    """
    if _hard_fits(generation, context):
        return generation, context, features, ()

    order = [t.tier for t in record.tier_estimates]      # XS..XL
    steps: list[DegradationStep] = []
    tier_cap: str | None = generation.tier
    context_cap: int | None = context.context_length
    feats = features

    def reresolve() -> tuple[GenerationChoice, ContextChoice]:
        g = select_generation(record, budget, config, capability_class, max_tier=tier_cap)
        c = select_context(g.tier, record, budget, config, capability_class,
                           max_context_cap=context_cap,
                           device_kv_budget_bytes=device_kv_budget_bytes)
        return g, c

    # Rung 1 — reduce context one step.
    lower = _next_lower_context(context.context_length, config.allowed_context_lengths)
    if lower is not None:
        context_cap = lower
        steps.append(DegradationStep(1, "reduce-context", f"context ≤ {lower}"))
        generation, context = reresolve()
        if _hard_fits(generation, context):
            return generation, context, feats, tuple(steps)

    # Rung 2 — disable HyDE / multi-hop.
    if feats.hyde or feats.multi_hop:
        feats = _replace_features(feats, hyde=False, multi_hop=False)
        steps.append(DegradationStep(2, "disable-retrieval-extensions", "HyDE + multi-hop off"))
        if _hard_fits(generation, context):
            return generation, context, feats, tuple(steps)

    # Rung 3 — disable cross-encoder reranker.
    if feats.reranking:
        feats = _replace_features(feats, reranking=False)
        steps.append(DegradationStep(3, "disable-reranker", "bi-encoder results only"))
        if _hard_fits(generation, context):
            return generation, context, feats, tuple(steps)

    # Rung 4 — disable speculative decoding.
    if feats.speculative_decoding:
        feats = _replace_features(feats, speculative_decoding=False)
        steps.append(DegradationStep(4, "disable-speculative-decoding", "drop draft model"))
        if _hard_fits(generation, context):
            return generation, context, feats, tuple(steps)

    # Rung 5 — drop the generation model one tier (repeat until it fits or floor).
    while True:
        lower_tier = _next_lower_tier(tier_cap or generation.tier, order)
        if lower_tier is None:
            break
        tier_cap = lower_tier
        steps.append(DegradationStep(5, "drop-tier", f"generation tier ≤ {lower_tier}"))
        generation, context = reresolve()
        if _hard_fits(generation, context):
            return generation, context, feats, tuple(steps)

    # Rung 6 — encoders to smallest variant on CPU (feature/routing note).
    steps.append(DegradationStep(6, "encoders-smallest-cpu", "smallest encoders, CPU only"))

    # Rung 7 — retrieval memory-mapped only, no resident cache.
    steps.append(DegradationStep(7, "retrieval-mmap-only", "drop resident retrieval cache"))
    if _hard_fits(generation, context):
        return generation, context, feats, tuple(steps)

    # Rung 8 — minimal mode.
    tier_cap = order[0]
    context_cap = min(config.allowed_context_lengths)
    feats = _replace_features(
        feats, hyde=False, multi_hop=False, reranking=False,
        speculative_decoding=False, adapters=False, code_execution=False,
    )
    steps.append(DegradationStep(
        8, "minimal-mode",
        "smallest model, minimum context, exact-search retrieval, code-exec disabled"))
    generation, context = reresolve()
    if _hard_fits(generation, context):
        return generation, context, feats, tuple(steps)

    # Even minimal mode does not fit → stop and report (§16: never swap to disk).
    raise CannotFitError(
        "Minimal mode still does not fit the memory budget on this host: "
        f"smallest tier '{generation.tier}' needs "
        f"{generation.quantized_gib:.1f} GiB × {config.safety_factor} but the "
        f"generation budget is {budget.generation_bytes / (1024**3):.2f} GiB. "
        "ARIA must not swap to disk; increase free RAM or lower the reserve."
    )


def _replace_features(feats: FeatureGates, **changes) -> FeatureGates:
    """Turn features off, recording *why* so status can explain the difference.

    A feature disabled by the ladder is a memory decision, not a capability
    decision, and the two read very differently to a user asking "why is
    reranking off on a machine that supports it?"
    """
    import dataclasses

    reasons = dict(feats.reasons)
    for name, value in changes.items():
        if value is False:
            reasons[name] = "switched off by the degradation ladder to fit available memory"
    return dataclasses.replace(feats, reasons=reasons, **changes)
