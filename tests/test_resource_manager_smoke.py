"""Resource Manager smoke tests — plan contracts and invariants.

Hardware-agnostic checks of the plan contracts:

  * plans are immutable and JSON-serializable,
  * the fractional memory math obeys (reserve floor, B = min(...), split),
  * the Session Plan never mutates the pinned Provisioning Plan,
  * the degradation ladder is driven by memory fit and reaches minimal / stop,
  * the memory watchdog escalates in the right order,
  * no core absolute memory constant leaks (budgets scale with detected RAM).

The calibration used here skips the sustained-load probe (fast, no CPU pegging).
Provisioning persistence is exercised with ``persist=False`` to avoid touching
the real cache during tests.

Run:  python -m pytest tests/ -q
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calibration import calibrate_host
from profiler import profile_host
from resource_manager.config import default_config
from resource_manager.degradation import CannotFitError
from resource_manager.memory import resolve_budget
from resource_manager.models import SessionPlan
from resource_manager.planner import plan_session
from resource_manager.watchdog import (
    MemoryWatchdog,
    WatchdogAction,
)

GIB = 1024 ** 3

# Compute the profile + calibration once (probes are the slow part).
_PROFILE = profile_host(run_bandwidth_probe=False)
_RECORD = calibrate_host(profile=_PROFILE, run_sustained_load=False, use_cache=False)


def _plan(available_gib: float | None = None) -> SessionPlan:
    override = int(available_gib * GIB) if available_gib is not None else None
    return plan_session(
        profile=_PROFILE, record=_RECORD,
        available_bytes_override=override, persist_provisioning=False,
    )


def test_plan_is_frozen_and_json():
    plan = _plan()
    try:
        plan.thread_count = 999  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("SessionPlan must be immutable (frozen).")
    json.dumps(plan.to_dict())  # must be serializable


def test_fractional_math_obeys_spec():
    config = default_config()
    # Force a known available figure so the assertions are exact.
    budget = resolve_budget(_PROFILE, config, available_bytes_override=8 * GIB)
    ram_total = _PROFILE.memory.total_bytes
    reserve = max(config.reserve_floor_bytes, int(config.reserve_pct * ram_total))
    assert budget.reserve_bytes == reserve
    assert budget.assistant_budget_bytes == min(8 * GIB, ram_total - reserve)
    # Component split sums to ~B (fractions sum to 1.0).
    parts = (budget.generation_bytes + budget.kv_cache_bytes + budget.encoder_bytes
             + budget.retrieval_cache_bytes + budget.orchestrator_bytes)
    assert abs(parts - budget.assistant_budget_bytes) <= 5  # rounding only


def test_budgets_scale_with_ram_no_absolute_constant():
    """Doubling detected RAM should ~double the generation budget (it is fractional)."""
    config = default_config()
    small = resolve_budget(_PROFILE, config, available_bytes_override=4 * GIB)
    large = resolve_budget(_PROFILE, config, available_bytes_override=12 * GIB)
    assert large.generation_bytes > small.generation_bytes


def test_session_does_not_mutate_provisioning():
    """Invariant: the session's assumed provisioning version is stable and the
    session carries no field that could rewrite pinned parameters."""
    plan = _plan()
    assert plan.provisioning_plan_version.startswith("prov-")
    # SessionPlan has no embedding/chunking/tokenizer fields at all.
    session_fields = {f.name for f in dataclasses.fields(SessionPlan)}
    for pinned in ("embedding_model_id", "chunk_prose_tokens", "index_schema_version"):
        assert pinned not in session_fields


def test_degradation_drops_tier_under_pressure():
    normal = _plan()
    squeezed = _plan(available_gib=1.5)
    order = [t.tier for t in _RECORD.tier_estimates]
    assert order.index(squeezed.generation.tier) <= order.index(normal.generation.tier)


def test_minimal_mode_stops_when_nothing_fits():
    """: if even minimal mode can't fit, stop and report rather than swap."""
    try:
        _plan(available_gib=0.4)
    except CannotFitError:
        return
    raise AssertionError("Expected CannotFitError when nothing fits.")


def test_watchdog_escalates_in_order():
    config = default_config()
    budget = resolve_budget(_PROFILE, config, available_bytes_override=8 * GIB)
    wd = MemoryWatchdog(budget)
    b = budget.assistant_budget_bytes
    # Healthy free memory → no action. Use the baseline so the drop rule doesn't fire.
    assert wd.assess(int(0.9 * b)).action == WatchdogAction.NONE
    # Progressively less free memory escalates. Fresh watchdogs so the
    # "available dropped since planning" rule doesn't dominate.
    def action_at(frac):
        w = MemoryWatchdog(dataclasses.replace(budget, ram_available_bytes=int(frac * b)))
        return w.assess(int(frac * b)).action
    assert action_at(0.15) == WatchdogAction.TRIM_CONTEXT
    assert action_at(0.10) == WatchdogAction.EVICT_KV
    assert action_at(0.05) == WatchdogAction.ABORT_TURN
    assert action_at(0.02) == WatchdogAction.REPLAN


def test_a_large_drop_with_memory_to_spare_is_not_an_event():
    """This rule must not fire on ARIA's own startup allocation.

    The watchdog was baselined on free RAM *before* the model and index loaded,
    so loading them looked like a 3 GiB catastrophe and every turn a few messages
    in was refused — on a machine with gigabytes free. A drop only matters when
    memory is also actually scarce.
    """
    config = default_config()
    budget = resolve_budget(_PROFILE, config, available_bytes_override=8 * GIB)
    watchdog = MemoryWatchdog(budget, baseline_available=8 * GIB)
    assert watchdog.assess(int(5 * GIB)).action == WatchdogAction.NONE


def test_a_large_drop_while_tight_does_replan():
    config = default_config()
    budget = resolve_budget(_PROFILE, config, available_bytes_override=8 * GIB)
    watchdog = MemoryWatchdog(budget, baseline_available=8 * GIB)
    tight = int(0.25 * budget.assistant_budget_bytes)     # a quarter of B left
    assert watchdog.assess(tight).action == WatchdogAction.REPLAN


def test_rebaselining_forgives_the_drop_that_already_happened():
    config = default_config()
    budget = resolve_budget(_PROFILE, config, available_bytes_override=8 * GIB)
    watchdog = MemoryWatchdog(budget, baseline_available=8 * GIB)
    tight = int(0.25 * budget.assistant_budget_bytes)
    assert watchdog.assess(tight).action == WatchdogAction.REPLAN
    watchdog.rebaseline(tight)
    assert watchdog.assess(tight).action == WatchdogAction.NONE


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {fn.__name__}: {exc}")
    raise SystemExit(1 if failures else 0)


def test_low_ram_profile_keeps_working_tools_and_scales_up():
    from profiler.accelerator import AcceleratorSurvey

    tiers = []
    for gib, cores in ((4, 2), (8, 4), (64, 16)):
        profile = dataclasses.replace(
            _PROFILE, memory=dataclasses.replace(_PROFILE.memory, total_bytes=gib * GIB),
            cpu=dataclasses.replace(_PROFILE.cpu, physical_cores=cores))
        plan = plan_session(profile=profile, record=_RECORD,
                            available_bytes_override=int(gib * GIB * 0.8),
                            persist_provisioning=False, accelerator_survey=AcceleratorSurvey())
        assert plan.features.web_access and plan.features.code_execution
        assert plan.generation.fits_generation_budget and plan.thread_count <= cores
        assert plan.context.kv_footprint_bytes <= plan.context.kv_budget_bytes
        tiers.append(plan.generation.params_b)
    assert tiers[0] < tiers[-1]
