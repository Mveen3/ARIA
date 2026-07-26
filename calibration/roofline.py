"""Roofline throughput estimator (Architecture §15 rationale).

Phase 2 has no inference backend, so it cannot *run* a model. Instead it turns
the measured host limits into first-order throughput estimates using the same
physics the spec's routing rules rest on:

  * **Decode is memory-bound.** Generating one token requires streaming the whole
    (quantized) weight set through the memory controller once. So:

        decode_tok/s  ≈  efficiency · sustained_bandwidth_bytes/s / weight_bytes

    This is the classic memory roofline and is why the spec routes decode to the
    CPU and treats bandwidth as first-class (§15).

  * **Prefill is compute-bound.** Processing one prompt token costs ≈ 2·params
    FLOPs (one forward pass). So:

        prefill_tok/s  ≈  efficiency · peak_FLOP/s / (2 · params)

    and TTFT for a context of ``ctx`` tokens ≈ ctx / prefill_tok/s.

The efficiency factors account for the gap between a synthetic memcpy/GEMM and a
real quantized-inference kernel (dequant overhead, attention, cache effects).
They are deliberately conservative and configurable. Every number produced here
is an **estimate** (``measured=False``); Phase 4 replaces it with a real
measurement behind the same ``TierEstimate`` contract.
"""

from __future__ import annotations

from .models import TierEstimate
from .slo import highest_class_meeting_decode
from .tiers import TIER_TABLE, ModelTier

GIB = 1024 ** 3

# Conservative fraction of the synthetic ceiling a real kernel achieves.
# NOTE these are rough by nature; prefill especially, because a real quantized
# int8/int4 kernel (with AVX-512 VNNI) and iGPU offload beat a float32 BLAS GEMM.
# The prefill/TTFT figures here are therefore a *CPU-only worst case*; Phase 4
# replaces them with real measurements.
DEFAULT_DECODE_EFFICIENCY = 0.70    # of sustained memcpy bandwidth
DEFAULT_PREFILL_EFFICIENCY = 0.50   # of peak BLAS GEMM throughput (CPU-only worst case)
_TTFT_CONTEXT_TOKENS = 2048         # representative context for the TTFT estimate


def estimate_tier(
    tier: ModelTier,
    *,
    sustained_bandwidth_gib_s: float | None,
    peak_gflop_s: float | None,
    generation_budget_gib: float,
    safety_factor: float,
    decode_efficiency: float = DEFAULT_DECODE_EFFICIENCY,
    prefill_efficiency: float = DEFAULT_PREFILL_EFFICIENCY,
) -> TierEstimate:
    fits = (tier.quantized_gib * safety_factor) <= generation_budget_gib

    est_decode = None
    if sustained_bandwidth_gib_s:
        weight_bytes = tier.quantized_gib * GIB
        bw_bytes = sustained_bandwidth_gib_s * GIB
        est_decode = decode_efficiency * bw_bytes / weight_bytes

    est_prefill = None
    est_ttft = None
    if peak_gflop_s:
        flops_per_token = 2.0 * tier.params_b * 1e9
        est_prefill = prefill_efficiency * (peak_gflop_s * 1e9) / flops_per_token
        if est_prefill > 0:
            est_ttft = _TTFT_CONTEXT_TOKENS / est_prefill

    meets = highest_class_meeting_decode(est_decode) if est_decode is not None else None

    note = ""
    if not fits:
        note = "Does not fit the (classification) generation budget on this host."
    elif est_decode is not None and meets is None:
        note = "Estimated decode is below even the C0 floor (≥4 tok/s)."

    return TierEstimate(
        tier=tier.name,
        params_b=tier.params_b,
        quantized_gib=tier.quantized_gib,
        fits_generation_budget=fits,
        est_decode_tok_s=round(est_decode, 1) if est_decode is not None else None,
        est_prefill_tok_s=round(est_prefill, 1) if est_prefill is not None else None,
        est_ttft_s=round(est_ttft, 2) if est_ttft is not None else None,
        meets_class_decode_slo=meets,
        measured=False,
        method="roofline-estimate",
        note=note,
    )


def estimate_all_tiers(
    *,
    sustained_bandwidth_gib_s: float | None,
    peak_gflop_s: float | None,
    generation_budget_gib: float,
    safety_factor: float,
) -> tuple[TierEstimate, ...]:
    return tuple(
        estimate_tier(
            t,
            sustained_bandwidth_gib_s=sustained_bandwidth_gib_s,
            peak_gflop_s=peak_gflop_s,
            generation_budget_gib=generation_budget_gib,
            safety_factor=safety_factor,
        )
        for t in TIER_TABLE
    )
