# ARIA Phase 3 — Resource Manager: Technical Explanation

What was implemented in Phase 3 and why. Section numbers (`§n`) refer to
`Ref_Matarials/ARIA_Architecture.md`.

Phase 3 is **Build Order step 3** (§32):

> *Resource Manager → Provisioning Plan and Session Plan from profile,
> calibration, and config; fractional math first, degradation ladder and memory
> watchdog second; Accelerator Scheduler for shared targets.*

It is the phase that makes ARIA "self-adapting": everything downstream consumes
the *resolved* plans and never re-derives a budget (§12).

---

## 1. The core idea

The Resource Manager converts **ground truth + policy** into **two plans**:

- **Provisioning Plan** — *pinned*. Decisions that define on-disk artifacts
  (embedding model, chunking, tokenizer, index schema). Changed only by an
  explicit re-provision.
- **Session Plan** — *floating*. Resolved every startup from current RAM: tier,
  context, threads, routing, feature gates, and the resolved **absolute**
  per-component budgets.

Two principles dominate the code:

1. **Fractional allocation (§4, §14).** No core absolute memory constant exists.
   Every byte budget is `fraction × detected_total`, resolved once, here. The same
   code and config scale from 8 GB to 64 GB.
2. **Two-phase stability (§13).** A Session decision may never mutate a
   Provisioning parameter, so a persisted index is always interpreted with the
   exact model that built it.

---

## 2. Code map

```
resource_manager/
├── config.py          # §31 Configuration Service — all policy defaults, overridable
├── model_specs.py     # representative per-tier architecture (for KV-cache math)
├── models.py          # frozen ProvisioningPlan / SessionPlan + sub-structures
├── memory.py          # §14 fractional math: reserve, B, component split, KV budget
├── session.py         # §15 tier / context / threads / routing / feature gates
├── provisioning.py    # §13 pinned plan: build, version, persist, protect
├── degradation.py     # §16 the 8-rung degradation ladder (+ CannotFitError)
├── watchdog.py        # §17 memory watchdog escalation policy
├── scheduler.py       # §15 accelerator scheduler (shared-target arbiter)
├── planner.py         # orchestrator → the two plans
└── render.py          # human-readable views
```

Same discipline as earlier phases: policy lives in focused modules; `planner.py`
only sequences them.

---

## 3. Fractional memory math (`memory.py`, §14)

Three steps, verbatim from the spec:

```
reserve = max(reserve_floor, reserve_pct · RAM_total)          # floor 4 GB, 25%
B       = min(RAM_available_at_startup, RAM_total − reserve)   # smaller wins
budget_c = fraction_c · B  for c in {generation .60, kv .22,   # split, sums to 1.0
                                     encoder .10, retrieval .03, orchestrator .05}
```

`B` uses *current available RAM* (read fresh from psutil in the planner, or
injected) so the Session Plan floats with real load — "keeps ARIA a good citizen"
(§14). The KV budget carries headroom: `0.22 · B · (1 − kv_margin)`,
`kv_margin = 0.10` (§15). `test_fractional_math_obeys_spec` and
`test_budgets_scale_with_ram_no_absolute_constant` lock this down.

---

## 4. Session resolution (`session.py`, §15)

**Tier selection.** From the calibration tier estimates (XS…XL), pick the largest
tier whose `quantized_size × safety_factor` (1.25) fits the `0.60·B` generation
budget **and** whose estimated sustained decode meets the class decode SLO (§6).
If none meets the SLO, take the largest that fits (degraded); if none fits, the
smallest (triggers the ladder). Decode comes straight from Phase 2's well-founded
bandwidth roofline.

**Context selection.** The largest allowed context (2k…32k) satisfying **both**:
- *Memory:* `KV_footprint(ctx) ≤ 0.22·B·(1−margin)`, and
- *Latency:* `ctx / prefill_throughput ≤ TTFT_budget(class)`.

`KV_footprint = 2 · n_layers · n_kv_heads · head_dim · elem_bytes · ctx`, from the
representative architecture in `model_specs.py` (real metadata arrives with the
GGUF in Phase 4). If no context meets both — which on a CPU-only host happens
because the prefill estimate is pessimistic — it picks the **smallest**
memory-fitting context to minimize the TTFT violation, matching §15's "reduce
context to help TTFT" intent, and flags `meets_ttft_slo = False`.

**Threads.** `clamp(round(physical · 0.75), 1, physical − 1)` — always leave one
core free (§15). On your 6-core host → 4.

**Device routing.** Each component is routed to its measured-preferred target.
Today `usable_compute_targets` is empty (no backend), so everything resolves to
CPU with a note that decode prefers CPU (bandwidth-bound) and prefill would prefer
the iGPU once a backend can drive it; iGPU offload = 0. The logic is written to
pick accelerators automatically once they become usable (Phase 4/8).

**Feature gates.** `reranking / speculative / adapters / HyDE / multi-hop /
code-execution` are enabled only when the finalized class ≥ each feature's minimum
class (§21, §24). At C0 they're all off — the base model serves every task via
prompt steering.

---

## 5. Provisioning plan (`provisioning.py`, §13)

Builds the pinned plan from config, with a **content-hash `plan_version`** over
the pinned fields, and persists it atomically to `data/plans/provisioning_plan.json`
(gitignored). The pinning invariant is enforced *operationally*:

- No plan on disk (or `--reprovision`) → build and persist a fresh one.
- Plan exists and matches config → reuse as-is.
- Plan exists but config's pinned params differ → **keep the persisted plan** and
  warn that an explicit re-provision (index rebuild) is required. A config edit
  can never silently change what a persisted index means.

The reranker family is pinned only if the class permits reranking at provisioning
time (§13). `test_session_does_not_mutate_provisioning` verifies the Session Plan
has no field capable of rewriting a pinned parameter.

---

## 6. Degradation ladder (`degradation.py`, §16)

The eight rungs are implemented in the spec's fixed order (reduce context → drop
retrieval extensions → drop reranker → drop speculative → drop a tier → smallest
CPU encoders → mmap-only retrieval → minimal mode). `apply_ladder` walks them,
re-resolving the plan after each memory-relevant rung, and **stops at the first
rung that makes the plan hard-fit**. If minimal mode still doesn't fit, it raises
`CannotFitError` — the spec's "stop and report the unmet requirement rather than
swap to disk."

**Design decision worth calling out.** The ladder is driven by the **hard
memory-fit constraint**, not by SLO *misses*. §16 lists "misses an SLO" as a
trigger too, but the only SLO inputs available in Phase 3 are Phase-2 *roofline
estimates* — notably a pessimistic CPU-only prefill/TTFT. Walking the ladder to
strip a perfectly serviceable plan down to minimal mode over an *estimate* would
be wrong, so SLO misses are instead recorded as `degraded=True` with explicit
warnings. Once Phase 4 supplies measured prefill/decode, SLO-triggered degradation
(and the runtime watchdog) act on real numbers. The ladder mechanics are fully
implemented and exercised by `test_minimal_mode_stops_when_nothing_fits` and
`test_degradation_drops_tier_under_pressure`.

---

## 7. Memory watchdog (`watchdog.py`, §17)

Implements the runtime escalation policy: as free memory (as a fraction of B)
falls, the watchdog escalates **trim context → evict KV → abort turn → re-plan**;
a large *drop* in available memory since planning (>25%) also forces a re-plan
even before the floor is hit. Thresholds are fractions of B (policy, not absolute
bytes), consistent with §4/§31. Re-planning reuses the same fractional policy and
never touches the Provisioning Plan (§17).

Phase-3 status: the *policy* is complete and unit-tested by feeding synthetic
readings (`test_watchdog_escalates_in_order`,
`test_watchdog_replans_on_large_available_drop`). The live sampler that calls it
during a real generation turn is wired up with the Orchestrator + backend (Phases
4/6) — this class is what they invoke.

---

## 8. Accelerator scheduler (`scheduler.py`, §15)

A single arbiter that serializes access to *shared, exclusive* compute targets
(iGPU/NPU share one memory bus, so concurrent heavy jobs thrash it). Components
`request()` a target for the duration of a `with` block; the CPU is treated as
non-exclusive (the OS multiplexes it), while iGPU/NPU are mutex-guarded. Only the
CPU is usable today, so there is little to arbitrate yet — but the contract is in
place for the Phase 4+ components that will request accelerator time.

---

## 9. How this satisfies the Phase-3 acceptance bar

| Requirement (§12–§17, §33) | Where it's met |
|---|---|
| Two plans from profile + calibration + config | `planner.py` → `SessionPlan`, `ProvisioningPlan` |
| Fractional math; **no core absolute memory constant** | `memory.py`; `test_budgets_scale_with_ram_no_absolute_constant` |
| Session never mutates Provisioning (§13) | `provisioning.py` operational guard; `test_session_does_not_mutate_provisioning` |
| Context meets BOTH KV-memory and TTFT constraints (§33.7) | `session.select_context` |
| Degradation ladder, in order, "never crash / never swap" | `degradation.py`; `test_minimal_mode_stops_when_nothing_fits` |
| Memory watchdog escalation (§17) | `watchdog.py`; watchdog tests |
| Accelerator scheduler for shared targets (§15) | `scheduler.py` |
| Plans immutable & serializable | frozen dataclasses; `test_plan_is_frozen_and_json` |
| No network I/O | pure computation + one local plan file |

---

## 10. Deliberate limitations (and who fixes them)

- **Model file is a placeholder.** Resolved and integrity-verified by the Model
  Registry in Phase 4; the plan carries a clear placeholder string.
- **KV footprint uses representative architecture.** Real layer/head/dim metadata
  comes from the GGUF header in Phase 4 (§19 `model_metadata()`), behind the same
  KV math.
- **Decode/TTFT are estimate-driven.** Inherited from Phase 2's roofline; Phase 4
  re-calibration replaces them, which will especially improve the TTFT picture.
- **Routing is CPU-only; iGPU offload = 0.** No backend drives accelerators yet
  (Phase 4/8); the routing logic already prefers them once usable.
- **Watchdog/scheduler are not yet live.** They're complete, tested components the
  Orchestrator (Phase 6) wires into a real turn.

Each limitation is discharged by a specific later phase that consumes these exact
plans — the point of building bottom-up.
