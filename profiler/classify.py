"""Provisional Capability Class (Architecture §5, §6, §11).

Capability Class (C0–C3) is the single gate for optional features and the
selector for service targets. The Profiler emits only a **provisional** label:
the class is *finalized* by combining the profile with the Calibration Record
(§11, Phase 2), because throughput is measured, not assumed.

The provisional label is a deterministic function of the profile (an invariant,
§11). It follows the Target Hardware Envelope table (§5): a host is placed in the
highest class whose *core-count and RAM minimums are both met*. Below the C0
minimum, ARIA must refuse to start (§5), so we surface a distinct
``"below-minimum"`` label with the unmet requirement named.
"""

from __future__ import annotations

from .models import CPUInfo, MemoryInfo
from .util import GIB

# Envelope thresholds from §5, expressed as (min physical cores, min RAM GiB).
# RAM uses a small tolerance because a nominal 16 GB machine reports ~14.6 GiB
# usable (firmware/iGPU carve-out); we compare against slightly rounded floors.
_CLASS_ENVELOPE = [
    ("C3", 12, 60.0),
    ("C2", 8, 30.0),
    ("C1", 8, 15.0),
    ("C0", 4, 7.5),
]
_C0_MIN_CORES = 4
_C0_MIN_RAM_GIB = 7.5


def classify(cpu: CPUInfo, memory: MemoryInfo) -> tuple[str, str]:
    """Return (class_label, rationale)."""
    cores = cpu.physical_cores or cpu.logical_cores or 0
    ram_gib = memory.total_bytes / GIB
    has_baseline_isa = any(
        f.present for f in cpu.isa_features if f.name in ("AVX2", "NEON")
    )

    # Below the C0 floor → refuse-to-start territory.
    if cores < _C0_MIN_CORES or ram_gib < _C0_MIN_RAM_GIB or not has_baseline_isa:
        unmet = []
        if cores < _C0_MIN_CORES:
            unmet.append(f"{cores} cores (need ≥ {_C0_MIN_CORES})")
        if ram_gib < _C0_MIN_RAM_GIB:
            unmet.append(f"{ram_gib:.1f} GiB RAM (need ≥ 8 GB)")
        if not has_baseline_isa:
            unmet.append("no AVX2/NEON baseline vector ISA")
        return "below-minimum", "Below C0 minimum: " + "; ".join(unmet)

    for label, min_cores, min_ram in _CLASS_ENVELOPE:
        if cores >= min_cores and ram_gib >= min_ram:
            rationale = (
                f"{cores} physical cores and {ram_gib:.1f} GiB RAM meet the {label} "
                "envelope (§5)."
            )
            gap = _next_class_gap(label, cores, ram_gib)
            if gap:
                rationale += " " + gap
            return label, rationale + " Provisional — finalized by Calibration (Phase 2)."

    # Meets C0 floor but not the C0 row's own (4, 7.5) — unreachable given checks
    # above, kept for totality.
    return "C0", "Meets minimum viable (C0) envelope. Provisional."


def _next_class_gap(current: str, cores: int, ram_gib: float) -> str:
    """Explain what keeps the host from the next class up (helps user context)."""
    order = ["C0", "C1", "C2", "C3"]
    idx = order.index(current)
    if idx == len(order) - 1:
        return ""
    nxt = order[idx + 1]
    for label, min_cores, min_ram in _CLASS_ENVELOPE:
        if label == nxt:
            missing = []
            if cores < min_cores:
                missing.append(f"{min_cores} cores")
            if ram_gib < min_ram:
                missing.append(f"{min_ram:.0f} GiB RAM")
            if missing:
                return f"Short of {nxt} by: {', '.join(missing)}."
    return ""
