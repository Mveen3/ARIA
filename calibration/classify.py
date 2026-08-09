"""Finalize the Capability Class.

The Profiler produces a *provisional* class from the hardware envelope (RAM plus
compute units, GPUs included). Calibration finalizes it by combining that
envelope with throughput, which must be a deterministic function of
(profile, calibration):

    finalized = min(
        profile envelope class,                  # what the hardware allows
        highest class the best fitting tier's    # what it actually achieves
        decode rate satisfies
    )

then, if the sustained-load probe saw throttling severe enough that the
thermally-derated decode would fall below the finalized class's own floor, step
down one class and say so. Calibration can confirm or downgrade the provisional
class; it never upgrades beyond what the hardware envelope allows.

Note that the decode figure starts as a CPU roofline estimate, so a GPU machine
is deliberately under-rated until setup measures the real model. That
measurement re-runs this arithmetic (see inference.recalibrate) and the class
rises to what the machine actually does.
"""

from __future__ import annotations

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
    """Return (finalized_class, provisional_class, rationale).

    The envelope class is taken from the profile rather than recomputed. The
    Profiler already weighed the GPUs into it; recomputing from ``(cpu, memory)``
    alone silently dropped that, which is how a machine with a discrete GPU ended
    up capped a whole class below the envelope its own profile reported.
    """
    provisional = profile.provisional_capability_class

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
            (f"No tier fits the generation budget; retaining envelope class "
             f"{provisional}. Decode throughput could not be estimated."),
        )

    best_decode = max(t.est_decode_tok_s for t in fitting)  # type: ignore[type-var]
    decode_class = highest_class_meeting_decode(best_decode) or "below-minimum"

    env_rank = class_rank(provisional)
    dec_rank = class_rank(decode_class)
    final_rank = min(env_rank, dec_rank)
    bound_by = "hardware envelope (RAM/compute units)" if env_rank <= dec_rank else "decode throughput"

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
        (f"Envelope class {provisional}; best fitting-tier decode "
         f"~{best_decode:.0f} tok/s meets the {decode_class} target."),
        f"Finalized {finalized}, bound by {bound_by}.",
    ]
    if bound_by.startswith("hardware envelope") and dec_rank > env_rank:
        parts.append(
            f"Decode headroom would allow {decode_class}; RAM and compute units are the limit."
        )
    if thermal_note:
        parts.append(thermal_note.strip())
    if not sustained_load.measured:
        parts.append("(Sustained-load probe did not run; thermal derating not applied.)")

    return finalized, provisional, " ".join(parts)
