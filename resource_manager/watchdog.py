"""Memory Watchdog and re-planning (Architecture §17).

A runtime watchdog supervises live memory pressure *throughout* a session, not
only at load time. Its authority escalates in a fixed order:

    1. trim the current turn's context,
    2. abort the current turn cleanly (user-visible reason),
    3. evict Prefix-KV Cache entries,
    4. trigger a full re-plan against freshly detected totals.

Re-planning also occurs on explicit user request, on a large change in available
memory, and on a load-time OOM signal from a backend. Re-planning reuses the same
fractional policy and **never touches the Provisioning Plan** (§17).

Phase-3 status: the escalation *policy* is implemented and unit-testable here by
feeding it memory readings. The live wiring (a background sampler during a real
generation turn) is added when the Orchestrator and a real backend exist
(Phases 4/6); this class is what they will call.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .models import MemoryBudget


class WatchdogAction(str, Enum):
    NONE = "none"
    TRIM_CONTEXT = "trim_context"
    ABORT_TURN = "abort_turn"
    EVICT_KV = "evict_kv"
    REPLAN = "replan"


@dataclass(frozen=True)
class WatchdogDecision:
    action: WatchdogAction
    reason: str
    headroom_bytes: int          # available − low-water mark (negative = over budget)


@dataclass(frozen=True)
class WatchdogThresholds:
    """Fractions of the assistant budget B at which each escalation fires.

    Expressed as fractions (policy, not absolute bytes) per §4/§31. As available
    RAM drops toward and below these marks, the watchdog escalates.
    """

    trim_context_at: float = 0.20     # < 20% of B free → trim context
    evict_kv_at: float = 0.12         # < 12% → evict prefix-KV entries
    abort_turn_at: float = 0.06       # < 6%  → abort the turn cleanly
    replan_at: float = 0.03           # < 3%  → full re-plan
    # A large swing in available memory (e.g. a browser launching) also re-plans.
    replan_on_available_drop_frac: float = 0.25


class MemoryWatchdog:
    """Stateless-per-decision supervisor. Construct with the active budget, then
    call :meth:`assess` with live readings during a turn."""

    def __init__(self, budget: MemoryBudget, thresholds: WatchdogThresholds | None = None):
        self._budget = budget
        self._t = thresholds or WatchdogThresholds()
        self._baseline_available = budget.ram_available_bytes

    def assess(self, available_bytes: int) -> WatchdogDecision:
        """Decide the escalation action for a live ``available_bytes`` reading."""
        b = max(1, self._budget.assistant_budget_bytes)
        frac_free = available_bytes / b

        # A large *drop* in available memory since planning → re-plan against
        # fresh totals, even if the absolute floor isn't hit yet.
        drop = self._baseline_available - available_bytes
        if drop > self._t.replan_on_available_drop_frac * self._baseline_available:
            return WatchdogDecision(
                WatchdogAction.REPLAN,
                f"Available RAM dropped {drop / (1024**3):.1f} GiB since planning "
                "(>25%); re-planning against fresh totals.",
                headroom_bytes=available_bytes - int(self._t.replan_at * b),
            )

        if frac_free < self._t.replan_at:
            action, why = WatchdogAction.REPLAN, "below 3% of B free"
        elif frac_free < self._t.abort_turn_at:
            action, why = WatchdogAction.ABORT_TURN, "below 6% of B free"
        elif frac_free < self._t.evict_kv_at:
            action, why = WatchdogAction.EVICT_KV, "below 12% of B free"
        elif frac_free < self._t.trim_context_at:
            action, why = WatchdogAction.TRIM_CONTEXT, "below 20% of B free"
        else:
            action, why = WatchdogAction.NONE, "memory pressure nominal"

        return WatchdogDecision(
            action=action,
            reason=f"{why} ({frac_free * 100:.0f}% of assistant budget free).",
            headroom_bytes=available_bytes - int(self._t.replan_at * b),
        )
