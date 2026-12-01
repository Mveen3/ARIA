"""Session resolution.

Resolves the floating, per-startup decisions: which generation tier to run, how
long a context fits, how many threads to use, and where each component executes.
Consumes the Calibration Record's per-tier estimates (decode/prefill) and the
resolved memory budget; produces the typed choices the Session Plan carries.

All the numbers it reasons about are measured (bandwidth/compute → calibration)
or configured fractions (budget); nothing is assumed.
"""

from __future__ import annotations

from calibration.models import CalibrationRecord, TierEstimate
from calibration.slo import slo_for
from profiler.models import CapabilityProfile

from .config import ResourceConfig
from .memory import kv_budget_bytes
from .model_specs import arch_for, kv_footprint_bytes
from .models import (
    ContextChoice,
    DeviceRouting,
    GenerationChoice,
    MemoryBudget,
)

GIB = 1024 ** 3
_MODEL_FILE_PLACEHOLDER = "pending: resolved by the Model Registry"


# --------------------------------------------------------------------------- #
# Generation tier                                                            #
# --------------------------------------------------------------------------- #
def select_generation(
    record: CalibrationRecord,
    budget: MemoryBudget,
    config: ResourceConfig,
    capability_class: str,
    *,
    max_tier: str | None = None,
    prefer: str = "balanced",
    device_capacity_bytes: int = 0,
) -> GenerationChoice:
    """Choose the generation tier.

    Three constraints, in order of how much they can be trusted:

    1. **RAM.** The quantized weights times a safety factor must fit the
       generation budget. Always binding.
    2. **The device.** ``device_capacity_bytes`` is what the chosen GPU can hold
       once scratch and the encoders have their share. A tier that exceeds it
       still *runs* — partially offloaded — but decodes at CPU speed, so
       "balanced" and "fastest" stay inside it and only "capable" spends it.
    3. **The decode target.** Applied only when the estimates come from a real
       measurement on this machine. Before that they are a CPU roofline, and on
       a GPU machine they are wrong by an order of magnitude — gating on them is
       how a laptop that runs a 3B model at 61 tok/s was given a 1.5B one.
    """
    gen_budget_gib = budget.generation_bytes / GIB
    slo = slo_for(capability_class)
    decode_floor = slo.decode_min_tok_s if slo else 0.0

    tiers = list(record.tier_estimates)  # XS..XL order
    if max_tier is not None:
        names = [t.tier for t in tiers]
        if max_tier in names:
            tiers = tiers[: names.index(max_tier) + 1]

    # Are the throughput numbers worth anything yet?
    measured_basis = any(
        t.measured or t.method.startswith("derived-from-measured") for t in tiers)

    def fits(t: TierEstimate) -> bool:
        return (t.quantized_gib * config.safety_factor) <= gen_budget_gib

    def fits_device(t: TierEstimate) -> bool:
        if not device_capacity_bytes:
            return True
        from inference.manifest import entry_for_tier

        entry = entry_for_tier(t.tier)
        weights = entry.size_bytes if entry else int(t.quantized_gib * GIB)
        arch = arch_for(t.tier)
        kv = kv_footprint_bytes(arch, config.min_working_context, config.kv_element_bytes) if arch else 0
        return weights + kv <= device_capacity_bytes

    def meets_slo(t: TierEstimate) -> bool:
        if not measured_basis:
            return True             # unmeasured roofline: not evidence of anything
        return t.est_decode_tok_s is not None and t.est_decode_tok_s >= decode_floor

    fitting = [t for t in tiers if fits(t)]
    qualified = [t for t in fitting if meets_slo(t)]
    on_device = [t for t in qualified if fits_device(t)]

    if on_device and prefer != "capable":
        chosen = on_device[-1]
        note = ("Largest tier that fits entirely on the selected device"
                + (" and meets the decode target." if measured_basis else "."))
        meets, does_fit = True, True
    elif qualified:
        chosen = qualified[-1]
        note = ("Largest tier the memory budget allows; it does not fit the device "
                "entirely, so part of it runs on the CPU."
                if device_capacity_bytes and not fits_device(chosen)
                else "Largest tier the memory budget allows.")
        meets, does_fit = True, True
    elif fitting:
        chosen = fitting[-1]
        note = "Largest fitting tier; measured decode is below the class target."
        meets, does_fit = False, True
    else:
        chosen = tiers[0]
        note = "No tier fits the generation budget; smallest selected (degradation required)."
        meets, does_fit = meets_slo(chosen), False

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
# Context length                                                             #
# --------------------------------------------------------------------------- #
def select_context(
    tier: str,
    record: CalibrationRecord,
    budget: MemoryBudget,
    config: ResourceConfig,
    capability_class: str,
    *,
    max_context_cap: int | None = None,
    device_kv_budget_bytes: int = 0,
) -> ContextChoice:
    """Largest allowed context satisfying both the KV-memory and latency limits.

    ``max_context_cap`` lets the degradation ladder force a lower ceiling.
    ``device_kv_budget_bytes`` is the VRAM actually left for the KV cache once
    the weights and encoders have their share; when generation runs on a
    discrete GPU that is the binding constraint, and sizing the context from
    system RAM instead is how a context gets chosen that the card cannot hold.
    """
    arch = arch_for(tier)
    kv_budget = kv_budget_bytes(budget, config.kv_margin)
    if device_kv_budget_bytes:
        kv_budget = min(kv_budget, device_kv_budget_bytes)
    slo = slo_for(capability_class)
    ttft_budget = slo.ttft_max_s if slo else None

    est = _estimate_for(record, tier)
    prefill = est.est_prefill_tok_s if est else None

    # Only let time-to-first-token veto a context length when the prefill figure
    # came from a real measurement. Before that it is a CPU roofline, and on a
    # GPU machine it is wrong by more than an order of magnitude — it declared
    # every context unreachable and pinned the window to its 2048-token floor on
    # a card that prefills at several thousand tokens a second.
    trust_latency = bool(est and (est.measured
                                  or est.method.startswith("derived-from-measured")))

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
        if not trust_latency:
            return True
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
            # Latency is unmeetable at every window (slow prefill). Shrink to
            # help, but never below the window the assistant's own prompt needs:
            # a context too small to hold the prompt does not make ARIA slower,
            # it makes every turn fail. A model this slow should be swapped for
            # a smaller one instead, which is what setup's step-down does.
            floor = min((c for c in mem_only if c >= config.min_working_context),
                        default=max(mem_only))
            chosen = floor
            note = ("Latency target unmeetable at any context; using the smallest "
                    "window that still holds the assistant's own prompt.")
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
        kv_metadata_estimated=True,     # representative arch until the model loads
        note=note,
    )


def context_fits_memory(context: ContextChoice) -> bool:
    return context.kv_footprint_bytes <= context.kv_budget_bytes


def _estimate_for(record: CalibrationRecord, tier: str) -> TierEstimate | None:
    return next((t for t in record.tier_estimates if t.tier == tier), None)


# --------------------------------------------------------------------------- #
# Threads                                                                    #
# --------------------------------------------------------------------------- #
def resolve_threads(profile: CapabilityProfile, config: ResourceConfig) -> int:
    physical = profile.cpu.physical_cores or profile.cpu.logical_cores or 1
    threads = round(physical * config.thread_pct)
    return max(1, min(threads, max(1, physical - 1)))


# --------------------------------------------------------------------------- #
# Device routing                                                              #
# --------------------------------------------------------------------------- #
def resolve_routing(
    tier: str,
    *,
    config: ResourceConfig,
    ram_kv_budget_bytes: int,
    state=None,
    survey=None,
) -> DeviceRouting:
    """Route generation, and decide the context and encoder placement with it.

    The old rule offloaded only to an integrated GPU, and only if a previous
    benchmark had voted yes — so a discrete GPU sat idle and a freshly installed
    ARIA always ran on the CPU. Now the device is chosen up front from what the
    backend reports, defaulting to the fastest usable one, and setup's
    measurement is what can *demote* it.

    Context length and encoder placement come back from the same call, because
    on a small card they are the same decision: KV cache and encoders live in
    the same VRAM as the weights, and sizing them from system RAM is what pushed
    a session past the card's capacity.
    """
    from inference.devices import ALL_LAYERS, resolve_placement
    from inference.manifest import entry_for_tier

    from .model_specs import arch_for, kv_bytes_per_token

    entry = entry_for_tier(tier)
    arch = arch_for(tier)
    weights = entry.size_bytes if entry else 0
    n_layers = arch.n_layers if arch else 0
    per_token = kv_bytes_per_token(arch, config.kv_element_bytes) if arch else 0

    placement = resolve_placement(
        weights_bytes=weights, n_layers=n_layers, kv_bytes_per_token=per_token,
        allowed_contexts=config.allowed_context_lengths,
        ram_kv_budget_bytes=ram_kv_budget_bytes, state=state, survey=survey)

    cpu = "CPU"
    if placement.device is None:
        return DeviceRouting(
            prefill_target=cpu, decode_target=cpu, embedding_target=cpu,
            rerank_target=cpu, index_search_target=cpu, gpu_layers=0,
            generation_device=cpu, device_kind="cpu", device_env={},
            context_length=placement.context_length,
            kv_budget_bytes=placement.kv_budget_bytes,
            encoder_gpu_layers=0, note=placement.reason)

    label = placement.device.description
    layers = (ALL_LAYERS if placement.gpu_layers >= ALL_LAYERS
              else min(placement.gpu_layers, n_layers))
    encoder_target = label if placement.encoders_on_device else cpu
    return DeviceRouting(
        prefill_target=label,
        decode_target=label if placement.full_offload else f"{label} + CPU",
        embedding_target=encoder_target,
        rerank_target=encoder_target,
        index_search_target=cpu,        # index search is CPU work over mmap'd files
        gpu_layers=layers,
        generation_device=label,
        device_kind=placement.kind,
        device_env=placement.env(),
        context_length=placement.context_length,
        kv_budget_bytes=placement.kv_budget_bytes,
        encoder_gpu_layers=(ALL_LAYERS if placement.encoders_on_device else 0),
        note=placement.reason,
    )
