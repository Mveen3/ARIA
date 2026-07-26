"""Per-class Service-Level Targets (Architecture §6).

These are the measurable targets the Resource Manager enforces per Capability
Class. Calibration uses two of them: the decode-throughput floor (to decide the
highest class an estimate satisfies) and the TTFT budget (to sanity-check
prefill). They are defaults; the spec calls them configurable (§31).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClassSLO:
    capability_class: str
    ttft_max_s: float                # time-to-first-token, interactive turn
    decode_min_tok_s: float          # sustained decode throughput floor
    retrieval_max_s: float           # retrieval end-to-end (not calibratable until Phase 5)


# Ordered low -> high (§6 table).
SLOS: tuple[ClassSLO, ...] = (
    ClassSLO("C0", 6.0, 4.0, 1.5),
    ClassSLO("C1", 3.0, 8.0, 1.0),
    ClassSLO("C2", 1.5, 15.0, 0.7),
    ClassSLO("C3", 1.0, 25.0, 0.5),
)

_BY_CLASS = {s.capability_class: s for s in SLOS}
_ORDER = [s.capability_class for s in SLOS]


def slo_for(capability_class: str) -> ClassSLO | None:
    return _BY_CLASS.get(capability_class)


def highest_class_meeting_decode(decode_tok_s: float) -> str | None:
    """Return the highest class whose decode floor is met, or None if below C0."""
    best: str | None = None
    for s in SLOS:
        if decode_tok_s >= s.decode_min_tok_s:
            best = s.capability_class
    return best


def class_rank(capability_class: str) -> int:
    """Numeric rank for min/max comparisons ('below-minimum' -> -1)."""
    return _ORDER.index(capability_class) if capability_class in _ORDER else -1


def class_at_rank(rank: int) -> str:
    if rank < 0:
        return "below-minimum"
    return _ORDER[min(rank, len(_ORDER) - 1)]
