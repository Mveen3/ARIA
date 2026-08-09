"""Provisional Capability Class (C0–C3) from the hardware envelope.

The class is the coarse label the rest of the system uses to size its ambitions.
It is *provisional* here: Calibration finalizes it against measured throughput,
because speed is measured, never assumed.

**Why this was rewritten.** The original envelope was a table of physical-core
and RAM minimums, and nothing else. On a 6-core laptop with 16 GiB of RAM and a
discrete RTX 3050 it returned C0 — the floor — because C1 demanded 8 cores. Every
optional feature is gated on the class, so a machine that decodes at 52 tok/s on
its GPU was treated like the weakest supported device and ran with everything
switched off. Core count was standing in for "how fast can this thing generate
tokens", and on any machine with a GPU that proxy is simply wrong.

The envelope now scores **compute units**: physical cores plus a credit for a
usable GPU, sized by what that GPU can actually hold. RAM stays a hard axis of
its own, because it is what bounds model size and how many components can be
resident at once — no amount of GPU makes 8 GiB of RAM into 32.
"""

from __future__ import annotations

from .models import CPUInfo, GPUInfo, MemoryInfo
from .util import GIB

# (class, min RAM GiB, min compute units). Ordered high → low; the first row a
# host satisfies on BOTH axes wins.
_CLASS_ENVELOPE = [
    ("C3", 24.0, 16),
    ("C2", 13.5, 10),
    ("C1", 11.0, 6),
    ("C0", 7.5, 4),
]
_C0_MIN_CORES = 4
_C0_MIN_RAM_GIB = 7.5

# GPU credit, in "compute units", against the core count. A discrete card with
# room for a mid-size model is worth roughly a second CPU of cores in practice;
# an iGPU shares the same DRAM as the CPU and is worth much less.
_CREDIT_DISCRETE_LARGE = 8       # ≥ 6 GiB VRAM: holds a 7B model outright
_CREDIT_DISCRETE_SMALL = 6       # < 6 GiB VRAM: holds a 3B model outright
_CREDIT_INTEGRATED = 2
_LARGE_VRAM_BYTES = 6 * GIB


def gpu_compute_units(gpus: tuple[GPUInfo, ...]) -> tuple[int, str]:
    """Compute-unit credit for the best usable GPU, with a one-line reason."""
    usable = [g for g in gpus if g.present and g.usable]
    if not usable:
        present = [g for g in gpus if g.present]
        if present:
            return 0, ("a GPU is present but no installed backend can drive it, "
                       "so it earns no credit")
        return 0, "no GPU detected"

    discrete = [g for g in usable if g.kind == "discrete"]
    if discrete:
        best = max(discrete, key=lambda g: g.vram_total_bytes or 0)
        vram = best.vram_total_bytes or 0
        if vram >= _LARGE_VRAM_BYTES:
            return _CREDIT_DISCRETE_LARGE, f"{best.model or best.vendor} ({vram / GIB:.0f} GiB VRAM)"
        label = f"{vram / GIB:.0f} GiB VRAM" if vram else "VRAM size unknown"
        return _CREDIT_DISCRETE_SMALL, f"{best.model or best.vendor} ({label})"

    best = usable[0]
    return _CREDIT_INTEGRATED, f"integrated {best.vendor} GPU (shares system RAM)"


def classify(
    cpu: CPUInfo,
    memory: MemoryInfo,
    gpus: tuple[GPUInfo, ...] = (),
) -> tuple[str, str]:
    """Return (class_label, rationale)."""
    cores = cpu.physical_cores or cpu.logical_cores or 0
    ram_gib = memory.total_bytes / GIB
    has_baseline_isa = any(
        f.present for f in cpu.isa_features if f.name in ("AVX2", "NEON")
    )

    # Below the C0 floor → refuse-to-start territory. A GPU cannot rescue a host
    # that cannot hold the runtime in RAM or lacks a vector ISA for the CPU path.
    if cores < _C0_MIN_CORES or ram_gib < _C0_MIN_RAM_GIB or not has_baseline_isa:
        unmet = []
        if cores < _C0_MIN_CORES:
            unmet.append(f"{cores} cores (need ≥ {_C0_MIN_CORES})")
        if ram_gib < _C0_MIN_RAM_GIB:
            unmet.append(f"{ram_gib:.1f} GiB RAM (need ≥ 8 GB)")
        if not has_baseline_isa:
            unmet.append("no AVX2/NEON baseline vector ISA")
        return "below-minimum", "Below C0 minimum: " + "; ".join(unmet)

    credit, gpu_reason = gpu_compute_units(gpus)
    units = cores + credit

    for label, min_ram, min_units in _CLASS_ENVELOPE:
        if ram_gib >= min_ram and units >= min_units:
            detail = f"{cores} physical cores"
            if credit:
                detail += f" + {credit} for {gpu_reason}"
            rationale = (
                f"{detail} = {units} compute units, with {ram_gib:.1f} GiB RAM, "
                f"meets the {label} envelope."
            )
            gap = _next_class_gap(label, ram_gib, units)
            if gap:
                rationale += " " + gap
            return label, rationale + " Provisional — finalized by calibration."

    return "C0", "Meets the minimum viable (C0) envelope. Provisional."


def _next_class_gap(current: str, ram_gib: float, units: int) -> str:
    """Explain what keeps the host from the next class up."""
    order = [row[0] for row in reversed(_CLASS_ENVELOPE)]     # C0 → C3
    idx = order.index(current)
    if idx == len(order) - 1:
        return ""
    nxt = order[idx + 1]
    for label, min_ram, min_units in _CLASS_ENVELOPE:
        if label == nxt:
            missing = []
            if ram_gib < min_ram:
                missing.append(f"{min_ram:.0f} GiB RAM")
            if units < min_units:
                missing.append(f"{min_units} compute units")
            if missing:
                return f"Short of {nxt} by: {', '.join(missing)}."
    return ""
