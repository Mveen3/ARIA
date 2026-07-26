"""Finalize the Capability Class (Architecture §6, §11).

Phase 1 produced a *provisional* class from the hardware envelope alone (cores +
RAM). Phase 2 *finalizes* it by combining that envelope with measured/estimated
throughput — "the Capability Class is finalized by combining the profile with
this record" (§11), and it must be a *deterministic function of (profile,
calibration)*.

The rule (deterministic and explainable):

    finalized = min(
        profile envelope class,                        # hardware ceiling (Phase 1)
        highest class whose decode SLO the best        # throughput ceiling (Phase 2)
        fitting tier's estimate can meet
    )

then, if the sustained-load probe saw throttling severe enough that the
thermally-derated decode would fall below the finalized class's own floor, step
down one class and say so. Calibration can *confirm or downgrade* the provisional
class; it never upgrades beyond what the hardware envelope allows.
"""

from __future__ import annotations

from profiler.classify import classify as classify_envelope
from profiler.models import CapabilityProfile

from .models import SustainedLoadResult, TierEstimate
from .slo import (
    class_at_rank,
    class_rank,
    highest_class_meeting_decode,
    slo_for,
)


def finalize_class(
    profile: CapabilityProfile,
    tier_estimates: tuple[TierEstimate, ...],
    sustained_load: SustainedLoadResult,
) -> tuple[str, str, str]:
    """Return (finalized_class, provisional_class, rationale)."""
    provisional, _ = classify_envelope(profile.cpu, profile.memory)

    if provisional == "below-minimum":
        return (
            "below-minimum",
            provisional,
            "Host is below the C0 hardware envelope; calibration cannot lift it.",
        )

    # Throughput ceiling: the best decode among tiers that actually fit.
    fitting = [t for t in tier_estimates if t.fits_generation_budget and t.est_decode_tok_s]
    if not fitting:
        return (
            provisional,
            provisional,
            f"No tier fits the generation budget; retaining envelope class {provisional}. "
            "Decode throughput could not be estimated.",
        )

    best_decode = max(t.est_decode_tok_s for t in fitting)  # type: ignore[type-var]
    decode_class = highest_class_meeting_decode(best_decode) or "below-minimum"

    env_rank = class_rank(provisional)
    dec_rank = class_rank(decode_class)
    final_rank = min(env_rank, dec_rank)
    bound_by = "hardware envelope (cores/RAM)" if env_rank <= dec_rank else "decode throughput"

    finalized = class_at_rank(final_rank)

    # Thermal step-down: if throttling would push sustained decode below this
    # class's own decode floor, drop one class.
    thermal_note = ""
    ratio = sustained_load.sustained_to_peak_ratio
    if sustained_load.throttling_observed and ratio is not None:
        floor = slo_for(finalized)
        derated = best_decode * ratio
        if floor is not None and derated < floor.decode_min_tok_s and final_rank > 0:
            final_rank -= 1
            finalized = class_at_rank(final_rank)
            thermal_note = (
                f" Stepped down one class: under sustained load the thermally-derated "
                f"decode (~{derated:.0f} tok/s) falls below the higher class's floor."
            )

    # Build a human rationale.
    parts = [
        f"Envelope class {provisional} (cores/RAM, Phase 1); "
        f"best fitting-tier estimated decode ~{best_decode:.0f} tok/s meets {decode_class} "
        f"decode SLO.",
        f"Finalized {finalized}, bound by {bound_by}.",
    ]
    if bound_by == "hardware envelope (cores/RAM)" and dec_rank > env_rank:
        parts.append(
            f"Decode headroom would allow {decode_class}; the CPU core/RAM envelope is the limit."
        )
    if thermal_note:
        parts.append(thermal_note.strip())
    if not sustained_load.measured:
        parts.append("(Sustained-load probe did not run; thermal derating not applied.)")

    return finalized, provisional, " ".join(parts)
