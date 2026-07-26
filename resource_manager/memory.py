"""Fractional memory math (Architecture §14).

The heart of the "measured, not assumed" and "fractional allocation" principles
(§4). Nothing here is a hard-coded byte budget: every absolute value is a
configured fraction times a *detected* total, resolved once, here.

    Step 1  reserve = max(reserve_floor, reserve_pct · RAM_total)
    Step 2  B       = min(RAM_available_at_startup, RAM_total − reserve)
    Step 3  each component budget = its fraction · B
"""

from __future__ import annotations

from profiler.models import CapabilityProfile

from .config import ResourceConfig
from .models import MemoryBudget


def resolve_budget(
    profile: CapabilityProfile,
    config: ResourceConfig,
    available_bytes_override: int | None = None,
) -> MemoryBudget:
    """Resolve the assistant budget B and the per-component absolute budgets.

    ``available_bytes_override`` lets the planner inject a current reading (or a
    test inject a synthetic one); otherwise the profile's captured available RAM
    is used.
    """
    ram_total = profile.memory.total_bytes
    ram_available = (
        available_bytes_override
        if available_bytes_override is not None
        else profile.memory.available_bytes
    )

    # Step 1 — reserve for the OS and the user's other apps.
    reserve = max(config.reserve_floor_bytes, int(config.reserve_pct * ram_total))

    # Step 2 — assistant budget B: the smaller of "polite under load" and
    # "never starve the OS" wins.
    b = min(ram_available, ram_total - reserve)
    b = max(0, b)

    split = config.budget_split
    budget = MemoryBudget(
        ram_total_bytes=ram_total,
        ram_available_bytes=ram_available,
        reserve_bytes=reserve,
        assistant_budget_bytes=b,
        generation_bytes=int(split.generation * b),
        kv_cache_bytes=int(split.kv_cache * b),
        encoder_bytes=int(split.encoder * b),
        retrieval_cache_bytes=int(split.retrieval_cache * b),
        orchestrator_bytes=int(split.orchestrator * b),
        fractions={
            "generation": split.generation,
            "kv_cache": split.kv_cache,
            "encoder": split.encoder,
            "retrieval_cache": split.retrieval_cache,
            "orchestrator": split.orchestrator,
        },
    )
    return budget


def kv_budget_bytes(budget: MemoryBudget, kv_margin: float) -> int:
    """The KV-cache budget with headroom: 0.22 · B · (1 − kv_margin) (§15)."""
    return int(budget.kv_cache_bytes * (1.0 - kv_margin))
