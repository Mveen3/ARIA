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
from calibration.slo import highest_class_meeting_decode

from .gateway import InferenceGateway
from .models import GenerationStats

_WARMUP_PROMPT = "Hello."
_MEASURE_SYSTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
_MEASURE_SUFFIX = (
    "<|im_start|>user\nWrite two short sentences about local, private software."
    "<|im_end|>\n<|im_start|>assistant\n"
)
_TTFT_CONTEXT_TOKENS = 2048   # keep consistent with calibration.roofline


def measure_throughput(gateway: InferenceGateway, *, max_tokens: int = 64) -> GenerationStats:
    """Run a short warmup + timed generation and return the measured stats."""
    # Warmup (kernels, thread pool, page-ins) — not timed.
    h = gateway.prefill(_MEASURE_SYSTEM)
    for _ in gateway.generate_stream(h, _MEASURE_SUFFIX, max_tokens=8):
        pass
    # Timed run.
    h = gateway.prefill(_MEASURE_SYSTEM)
    for _ in gateway.generate_stream(h, _MEASURE_SUFFIX, max_tokens=max_tokens):
        pass
    stats = gateway.last_stats
    if stats is None:
        raise RuntimeError("No generation stats produced during measurement.")
    return stats


def apply_measurement(
    record: CalibrationRecord, tier: str, stats: GenerationStats,
) -> CalibrationRecord:
    """Return a new record with `tier`'s estimate replaced by measured values."""
    decode = stats.decode_tok_s
    prefill = stats.prefill_tok_s
    ttft = round(_TTFT_CONTEXT_TOKENS / prefill, 2) if prefill else None
    meets = highest_class_meeting_decode(decode) if decode is not None else None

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
                method="measured-llama.cpp-cpu",
                note="Measured on this host with the real GGUF backend (Phase 4).",
            )
        new_estimates.append(t)

    return dataclasses.replace(
        record,
        tier_estimates=tuple(new_estimates),
        estimated=any(not e.measured for e in new_estimates),
    )


def recalibrate_and_cache(
    record: CalibrationRecord, tier: str, stats: GenerationStats,
) -> CalibrationRecord:
    """Apply the measurement and persist the updated record to the calibration cache."""
    updated = apply_measurement(record, tier, stats)
    cal_cache.save_record(updated.to_dict())
    return updated
