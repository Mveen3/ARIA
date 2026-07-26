"""Session resolution (Architecture §15).

Resolves the floating, per-startup decisions: which generation tier to run, how
long a context fits, how many threads to use, and where each component executes.
Consumes the Calibration Record's per-tier estimates (decode/prefill) and the
resolved memory budget; produces the typed choices the Session Plan carries.

All the numbers it reasons about are measured (bandwidth/compute → calibration)
or configured fractions (budget); nothing is assumed.
"""

from __future__ import annotations

from calibration.models import CalibrationRecord, TierEstimate
from calibration.slo import class_rank, slo_for
from profiler.models import CapabilityProfile

from .config import ResourceConfig
from .memory import kv_budget_bytes
from .model_specs import arch_for, kv_footprint_bytes
from .models import (
    ContextChoice,
    DeviceRouting,
    FeatureGates,
    GenerationChoice,
    MemoryBudget,
)

GIB = 1024 ** 3
_MODEL_FILE_PLACEHOLDER = "pending: resolved by Model Registry (Phase 4)"


# --------------------------------------------------------------------------- #
# Generation tier (§15)                                                       #
# --------------------------------------------------------------------------- #
def select_generation(
    record: CalibrationRecord,
    budget: MemoryBudget,
    config: ResourceConfig,
    capability_class: str,
    *,
    max_tier: str | None = None,
) -> GenerationChoice:
    """Largest tier whose quantized_size·safety fits the generation budget AND
    whose estimated sustained decode meets the class decode SLO; degrade per §15
    if none qualifies. ``max_tier`` caps the candidate set (used by the
    degradation ladder to drop a tier)."""
    gen_budget_gib = budget.generation_bytes / GIB
    slo = slo_for(capability_class)
    decode_floor = slo.decode_min_tok_s if slo else 0.0

    tiers = list(record.tier_estimates)  # XS..XL order
    if max_tier is not None:
        names = [t.tier for t in tiers]
        if max_tier in names:
            tiers = tiers[: names.index(max_tier) + 1]

    def fits(t: TierEstimate) -> bool:
        return (t.quantized_gib * config.safety_factor) <= gen_budget_gib

    def meets_slo(t: TierEstimate) -> bool:
        return t.est_decode_tok_s is not None and t.est_decode_tok_s >= decode_floor

    fitting = [t for t in tiers if fits(t)]
    fitting_and_slo = [t for t in fitting if meets_slo(t)]

    if fitting_and_slo:
        chosen = fitting_and_slo[-1]          # largest fitting tier meeting the SLO
        note = "Largest fitting tier meeting the class decode SLO."
        meets = True
        does_fit = True
    elif fitting:
        chosen = fitting[-1]                   # largest fitting tier (SLO missed → degraded)
        note = "Largest fitting tier; decode SLO not met by estimate (degraded)."
        meets = False
        does_fit = True
    else:
        chosen = tiers[0]                       # smallest tier; does not even fit
        note = "No tier fits the generation budget; smallest selected (degradation required)."
        meets = meets_slo(chosen)
        does_fit = False

    return GenerationChoice(
        tier=chosen.tier,
        params_b=chosen.params_b,
        quantized_gib=chosen.quantized_gib,
        model_file=_MODEL_FILE_PLACEHOLDER,
        fits_generation_budget=does_fit,
        est_decode_tok_s=chosen.est_decode_tok_s,
        meets_decode_slo=meets,
        note=note,
    )


# --------------------------------------------------------------------------- #
# Context length (§15)                                                        #
# --------------------------------------------------------------------------- #
def select_context(
    tier: str,
    record: CalibrationRecord,
    budget: MemoryBudget,
    config: ResourceConfig,
    capability_class: str,
    *,
    max_context_cap: int | None = None,
) -> ContextChoice:
    """Largest allowed context satisfying BOTH the KV-memory and TTFT-latency
    constraints (§15). ``max_context_cap`` lets the degradation ladder force a
    lower ceiling."""
    arch = arch_for(tier)
    kv_budget = kv_budget_bytes(budget, config.kv_margin)
    slo = slo_for(capability_class)
    ttft_budget = slo.ttft_max_s if slo else None

    est = _estimate_for(record, tier)
    prefill = est.est_prefill_tok_s if est else None

    allowed = [c for c in sorted(config.allowed_context_lengths)
               if max_context_cap is None or c <= max_context_cap]
    if not allowed:
        allowed = [min(config.allowed_context_lengths)]

    def kv_bytes(ctx: int) -> int:
        return kv_footprint_bytes(arch, ctx, config.kv_element_bytes) if arch else 0

    def ttft(ctx: int) -> float | None:
        return (ctx / prefill) if prefill else None

    def mem_ok(ctx: int) -> bool:
        return kv_bytes(ctx) <= kv_budget

    def ttft_ok(ctx: int) -> bool:
        t = ttft(ctx)
        return ttft_budget is None or (t is not None and t <= ttft_budget)

    both = [c for c in allowed if mem_ok(c) and ttft_ok(c)]
    if both:
        chosen = max(both)
        note = "Largest context satisfying both KV-memory and TTFT-latency constraints."
        meets_ttft = True
    else:
        mem_only = [c for c in allowed if mem_ok(c)]
        if mem_only:
            # TTFT is unmeetable at every context (slow prefill): pick the
            # SMALLEST memory-fitting context to minimize the TTFT violation,
            # matching §15's "reduce context to help TTFT" intent.
            chosen = min(mem_only)
            note = "TTFT SLO unmeetable at any context; smallest memory-fitting context chosen."
            meets_ttft = ttft_ok(chosen)
        else:
            chosen = min(allowed)
            note = "Even the smallest context exceeds the KV budget (degradation required)."
            meets_ttft = False

    return ContextChoice(
        context_length=chosen,
        kv_footprint_bytes=kv_bytes(chosen),
        kv_budget_bytes=kv_budget,
        est_prefill_tok_s=prefill,
        est_ttft_s=round(ttft(chosen), 2) if ttft(chosen) is not None else None,
        ttft_budget_s=ttft_budget,
        meets_ttft_slo=meets_ttft,
        kv_metadata_estimated=True,     # representative arch until Phase 4
        note=note,
    )


def context_fits_memory(context: ContextChoice) -> bool:
    return context.kv_footprint_bytes <= context.kv_budget_bytes


def _estimate_for(record: CalibrationRecord, tier: str) -> TierEstimate | None:
    return next((t for t in record.tier_estimates if t.tier == tier), None)


# --------------------------------------------------------------------------- #
# Threads (§15)                                                               #
# --------------------------------------------------------------------------- #
def resolve_threads(profile: CapabilityProfile, config: ResourceConfig) -> int:
    physical = profile.cpu.physical_cores or profile.cpu.logical_cores or 1
    threads = round(physical * config.thread_pct)
    return max(1, min(threads, max(1, physical - 1)))


# --------------------------------------------------------------------------- #
# Device routing (§15)                                                        #
# --------------------------------------------------------------------------- #
def resolve_routing(
    profile: CapabilityProfile,
    igpu_measured_beneficial: bool | None = None,
) -> DeviceRouting:
    """Route each compute-heavy component to its measured-preferred target (§15).

    Three conditions must all hold before anything is offloaded to the iGPU:
      1. the host actually has an integrated GPU,
      2. the installed backend build can drive it (§10 accelerator rule — a plan
         must never specify an offload the runtime would silently ignore), and
      3. Phase 8 measured a real gain here (§32 measured benefit).
    """
    cpu = "CPU"
    igpu_present = profile.integrated_gpu.present

    try:
        from inference.gguf_backend import GGUFBackend

        backend_can_offload = GGUFBackend.supports_gpu_offload()
    except Exception:
        backend_can_offload = False

    use_igpu = bool(igpu_present and backend_can_offload and igpu_measured_beneficial)

    if use_igpu:
        gpu = f"iGPU ({profile.integrated_gpu.vendor})"
        # Offload every layer: on a unified-memory host the weights are charged to
        # the same budget either way (§15), so partial offload buys nothing.
        layers = 99
        note = ("Generation offloaded to the integrated GPU: measured faster here "
                "(§15 routing by measured preference, §32 measured benefit).")
        prefill = decode = gpu
    else:
        layers = 0
        prefill = decode = cpu
        if igpu_present and not backend_can_offload:
            note = ("iGPU present but the installed llama.cpp build has no "
                    "accelerator path; routing to CPU rather than planning an "
                    "offload the runtime would ignore (§10).")
        elif igpu_present:
            note = ("iGPU usable but not measured beneficial (or not yet tuned); "
                    "staying on CPU. Run `tune` to measure it.")
        else:
            note = "No integrated GPU detected; all components on CPU."

    return DeviceRouting(
        prefill_target=prefill,
        decode_target=decode,
        embedding_target=cpu,          # encoders stay on CPU unless measured better
        rerank_target=cpu,
        index_search_target=cpu,       # §15: index search is CPU over mmap
        igpu_offload_layers=layers,
        note=note,
    )


# --------------------------------------------------------------------------- #
# Feature gates (§21, §24)                                                    #
# --------------------------------------------------------------------------- #
def _gate(min_class: str, current: str) -> bool:
    cur = class_rank(current)
    return cur >= 0 and cur >= class_rank(min_class)


def resolve_features(
    config: ResourceConfig,
    capability_class: str,
    measured: dict[str, bool] | None = None,
) -> FeatureGates:
    """Resolve optional-feature gates.

    A feature needs BOTH gates to be on (§21, §32):
      * the Capability Class must meet its minimum, and
      * where Phase 8 measured it on this host, the measurement must have won.

    ``measured`` comes from the tuning report (``benchmark.load_decisions()``).
    A feature absent from the report is governed by the class gate alone — we do
    not disable something merely because it has not been benchmarked yet.
    """
    measured = measured or {}

    def gate(name: str, min_class: str) -> bool:
        if not _gate(min_class, capability_class):
            return False
        return measured.get(name, True)

    return FeatureGates(
        reranking=gate("reranking", config.reranking_min_class),
        speculative_decoding=gate("speculative_decoding",
                                  config.speculative_decoding_min_class),
        adapters=gate("task_adapters", config.adapters_min_class),
        hyde=gate("hyde", config.hyde_min_class),
        multi_hop=gate("multi_hop", config.multihop_min_class),
        code_execution=gate("code_execution", config.code_execution_min_class),
    )
