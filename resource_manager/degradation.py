"""Fit model weights and the context window to their respective memory budgets."""

from __future__ import annotations

from collections.abc import Callable

from calibration.models import CalibrationRecord

from .config import ResourceConfig
from .models import ContextChoice, DegradationStep, FeatureGates, GenerationChoice, MemoryBudget
from .session import context_fits_memory, select_context, select_generation


class CannotFitError(RuntimeError):
    """Even the smallest local model and working window exceed the budget."""


def apply_ladder(
    record: CalibrationRecord,
    budget: MemoryBudget,
    config: ResourceConfig,
    capability_class: str,
    generation: GenerationChoice,
    context: ContextChoice,
    features: FeatureGates,
    device_kv_budget_bytes: int = 0,
    *,
    context_for_tier: Callable[[str], ContextChoice] | None = None,
) -> tuple[GenerationChoice, ContextChoice, FeatureGates, tuple[DegradationStep, ...]]:
    """Reduce context or weights. Disabling tools cannot free either allocation."""
    order = [t.tier for t in record.tier_estimates]
    steps = []
    while True:
        if generation.fits_generation_budget and context_fits_memory(context):
            return generation, context, features, tuple(steps)
        idx = order.index(generation.tier)
        if generation.fits_generation_budget and context.context_length > min(config.allowed_context_lengths):
            context = select_context(generation.tier, record, budget, config, capability_class,
                                     max_context_cap=min(config.allowed_context_lengths),
                                     device_kv_budget_bytes=context.kv_budget_bytes)
            steps.append(DegradationStep(1, "reduce-context", f"context ≤ {context.context_length}"))
            continue
        if idx == 0:
            raise CannotFitError(
                f"Tier {generation.tier} and its minimum context exceed the available memory. "
                f"Generation budget {budget.generation_bytes / 2**30:.2f} GiB, "
                f"KV budget {context.kv_budget_bytes / 2**30:.2f} GiB. Free memory and retry.")
        generation = select_generation(record, budget, config, capability_class, max_tier=order[idx - 1])
        steps.append(DegradationStep(5, "drop-tier", f"generation tier ≤ {generation.tier}"))
        context = (context_for_tier(generation.tier) if context_for_tier else
                   select_context(generation.tier, record, budget, config, capability_class,
                                  device_kv_budget_bytes=device_kv_budget_bytes))
