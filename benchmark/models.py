"""Benchmark data model (Architecture §32).

A decision record per extension: what the baseline was, what the extension
achieved, the delta, and the verdict — plus *why*. The verdict is what the
Resource Manager's feature gates consult, so the whole chain from measurement to
runtime behaviour is auditable.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "tuning.v1"


@dataclass(frozen=True)
class ExtensionResult:
    """One extension, measured against a baseline on this host."""

    name: str                       # "speculative_decoding" | "hyde" | ...
    metric: str                     # what was measured, e.g. "decode tok/s"
    baseline: float | None
    with_extension: float | None
    delta_pct: float | None         # positive = the extension helped
    enabled: bool                   # the decision
    reason: str
    class_gate: str = ""            # min Capability Class the spec/config requires
    class_gate_met: bool = True
    measured: bool = True
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class TuningReport:
    schema_version: str
    generated_at: str
    profile_fingerprint: str
    capability_class: str
    tier: str
    results: tuple[ExtensionResult, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "profile_fingerprint": self.profile_fingerprint,
            "capability_class": self.capability_class,
            "tier": self.tier,
            "results": [r.to_dict() for r in self.results],
            "notes": list(self.notes),
        }

    def decisions(self) -> dict[str, bool]:
        """The measured feature gates: {extension_name: enabled}.

        Only results that were actually measured are reported. An extension that
        could not be benchmarked (its model was missing, there was no index yet)
        must fall back to the capability-based default rather than be recorded as
        a loss it never had the chance to avoid.
        """
        return {r.name: r.enabled for r in self.results if r.measured}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TuningReport:
        return cls(
            schema_version=d["schema_version"],
            generated_at=d["generated_at"],
            profile_fingerprint=d["profile_fingerprint"],
            capability_class=d["capability_class"],
            tier=d["tier"],
            results=tuple(ExtensionResult(**r) for r in d["results"]),
            notes=tuple(d.get("notes", ())),
        )
