"""Real-backend re-calibration (Architecture §10 "on demand", §33 self-adapting).

Phase 2 could only *estimate* decode/prefill from a roofline because no backend
existed. Now one does — so we measure the real thing and fold it back into the
Calibration Record. This closes the self-optimizing loop the architecture is
built around: measured throughput on *this* machine replaces the estimate, and
the next Session Plan is resolved from measured numbers.

We measure the *loaded tier only* (the one the Resource Manager selected for this
host); that tier's estimate is replaced with `measured=True` values and the
record is re-cached. Other tiers keep their roofline estimates until they too are
run.
"""

from __future__ import annotations

import dataclasses

from calibration import cache as cal_cache
from calibration.models import CalibrationRecord
from calibration.slo import class_at_rank, class_rank, highest_class_meeting_decode

from .gateway import InferenceGateway
from .models import GenerationStats

_WARMUP_PROMPT = "Hello."
_MEASURE_SYSTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
_MEASURE_SUFFIX = (
    "<|im_start|>user\nWrite two short sentences about local, private software."
    "<|im_end|>\n<|im_start|>assistant\n"
)
_TTFT_CONTEXT_TOKENS = 2048   # keep consistent with calibration.roofline


def measure_throughput(gateway: InferenceGateway, *, max_tokens: int = 64,
                       rounds: int = 3) -> GenerationStats:
    """Warm up properly, then take the best of several timed runs.

    Best-of-N rather than a single sample, because interference is one-sided:
    another process, a GPU clock still ramping, or a driver compiling shaders can
    only make a run slower, never faster. The fastest round is therefore the
    closest to what the machine can actually do — which is what the tier and
    feature decisions need, and it is what lets setup produce the same answer on
    a machine the user is still using.

    A single sample was not merely noisy: one bad reading was recorded as the
    machine's decode rate, propagated to every other tier, and picked the model.
    """
    # Warm up until the numbers stop improving: kernels, thread pools, page-ins
    # and Vulkan pipeline compilation all land in the first couple of runs.
    for _ in range(2):
        handle = gateway.prefill(_MEASURE_SYSTEM)
        for _ in gateway.generate_stream(handle, _MEASURE_SUFFIX, max_tokens=16):
            pass

    best: GenerationStats | None = None
    for _ in range(max(1, rounds)):
        handle = gateway.prefill(_MEASURE_SYSTEM)
        for _ in gateway.generate_stream(handle, _MEASURE_SUFFIX, max_tokens=max_tokens):
            pass
        stats = gateway.last_stats
        if stats is None:
            continue
        if best is None or (stats.decode_tok_s or 0) > (best.decode_tok_s or 0):
            best = stats
    if best is None:
        raise RuntimeError("No generation stats produced during measurement.")
    return best


def apply_measurement(
    record: CalibrationRecord, tier: str, stats: GenerationStats,
    *, device_label: str = "CPU", scale_other_tiers: bool = True,
) -> CalibrationRecord:
    """Return a new record with `tier`'s estimate replaced by measured values.

    Two things happen beyond recording the number.

    **Every other tier is re-estimated from it.** Decode is bandwidth-bound —
    each token streams the whole weight set once — so one measurement fixes the
    device's effective bandwidth, and the other tiers follow by dividing it by
    their own size. Without this, a machine that runs its model on a GPU still
    judges every *other* tier by a CPU roofline, and the tier selector refuses
    the larger model it could comfortably run. That is not hypothetical: it is
    why a 3B model that decodes at 57 tok/s on this GPU lost its slot to a 1.5B
    one whose CPU estimate happened to look better.

    **The finalized Capability Class is recomputed.** The class that produced
    the original estimate assumed CPU decode, so a GPU machine would otherwise
    stay pinned to the class its slowest possible configuration earned.
    """
    decode = stats.decode_tok_s
    prefill = stats.prefill_tok_s
    ttft = round(_TTFT_CONTEXT_TOKENS / prefill, 2) if prefill else None
    meets = highest_class_meeting_decode(decode) if decode is not None else None

    anchor = next((t for t in record.tier_estimates if t.tier == tier), None)
    # GiB/s the device sustains, from "one token = one pass over the weights".
    effective_bandwidth = (
        (decode or 0.0) * anchor.quantized_gib if anchor and decode else 0.0)
    prefill_scale = (
        (prefill or 0.0) * anchor.quantized_gib if anchor and prefill else 0.0)

    new_estimates = []
    for t in record.tier_estimates:
        if t.tier == tier:
            t = dataclasses.replace(
                t,
                est_decode_tok_s=decode,
                est_prefill_tok_s=prefill,
                est_ttft_s=ttft,
                meets_class_decode_slo=meets,
                measured=True,
                method=f"measured-llama.cpp-{device_label.lower()}",
                note=f"Measured on this host, running on {device_label}.",
            )
        elif scale_other_tiers and effective_bandwidth and t.quantized_gib > 0:
            derived_decode = round(effective_bandwidth / t.quantized_gib, 1)
            derived_prefill = (round(prefill_scale / t.quantized_gib, 1)
                               if prefill_scale else t.est_prefill_tok_s)
            t = dataclasses.replace(
                t,
                est_decode_tok_s=derived_decode,
                est_prefill_tok_s=derived_prefill,
                est_ttft_s=(round(_TTFT_CONTEXT_TOKENS / derived_prefill, 2)
                            if derived_prefill else None),
                meets_class_decode_slo=highest_class_meeting_decode(derived_decode),
                measured=False,
                method=f"derived-from-measured-{device_label.lower()}",
                note=(f"Scaled from the measured tier {tier} on {device_label} "
                      "(decode is bandwidth-bound, so it scales with model size)."),
            )
        new_estimates.append(t)

    finalized, rationale = _reclassify(record, tuple(new_estimates), device_label)
    return dataclasses.replace(
        record,
        tier_estimates=tuple(new_estimates),
        estimated=any(not e.measured for e in new_estimates),
        finalized_capability_class=finalized,
        class_rationale=rationale,
    )


def _reclassify(
    record: CalibrationRecord,
    estimates: tuple,
    device_label: str,
) -> tuple[str, str]:
    """Finalized class = min(hardware envelope, class the measured decode earns)."""
    measured = [t for t in estimates if t.measured and t.est_decode_tok_s]
    if not measured:
        return record.finalized_capability_class, record.class_rationale

    best = max(t.est_decode_tok_s for t in measured)
    decode_class = highest_class_meeting_decode(best) or "below-minimum"
    envelope = record.provisional_class_from_profile
    final_rank = min(class_rank(envelope), class_rank(decode_class))
    finalized = class_at_rank(final_rank)
    bound_by = ("hardware envelope (RAM/compute units)"
                if class_rank(envelope) <= class_rank(decode_class)
                else "measured decode throughput")
    return finalized, (
        f"Measured {best:.1f} tok/s decode on {device_label}, which meets the "
        f"{decode_class} decode target; hardware envelope allows {envelope}. "
        f"Finalized {finalized}, bound by {bound_by}."
    )


def recalibrate_and_cache(
    record: CalibrationRecord, tier: str, stats: GenerationStats,
    *, device_label: str = "CPU",
) -> CalibrationRecord:
    """Apply the measurement and persist the updated record to the calibration cache."""
    updated = apply_measurement(record, tier, stats, device_label=device_label)
    cal_cache.save_record(updated.to_dict())
    return updated
