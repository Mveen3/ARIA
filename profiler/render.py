"""Human-readable rendering of a Capability Profile.

The JSON form (``profile.to_dict()``) is the machine contract consumed by later
phases; this module is purely for the operator looking at a terminal. It is
intentionally dependency-free (no rich/colour libraries) so it runs anywhere the
profiler runs.
"""

from __future__ import annotations

from .models import CapabilityProfile
from .util import GIB


def _gib(n: int | None) -> str:
    if not n:
        return "—"
    return f"{n / GIB:.1f} GiB"


def _mhz(n: float | None) -> str:
    return f"{n / 1000:.2f} GHz" if n else "—"


def _yn(b: bool) -> str:
    return "yes" if b else "no"


def _line(label: str, value: str, width: int = 26) -> str:
    return f"  {label:<{width}} {value}"


def render_text(p: CapabilityProfile) -> str:
    out: list[str] = []
    add = out.append

    add("=" * 68)
    add(" ARIA — Host Capability Profile (Phase 1: Hardware Profiler)")
    add("=" * 68)
    add(_line("Schema", p.schema_version))
    add(_line("Generated (UTC)", p.generated_at))
    add(_line("Provisional class", p.provisional_capability_class))
    add(_line("  rationale", p.class_rationale, width=24))
    add("")

    # Platform
    add("PLATFORM")
    add(_line("OS", f"{p.platform.os} {p.platform.os_release}"))
    add(_line("Architecture", p.platform.architecture))
    add(_line("Python", p.platform.python_version))
    add("")

    # CPU
    c = p.cpu
    add("CPU")
    add(_line("Vendor / model", f"{c.vendor} — {c.model}"))
    add(_line("Cores", f"{c.physical_cores} physical / {c.logical_cores} logical"))
    add(_line("Clocks", f"base {_mhz(c.base_clock_mhz)}, boost {_mhz(c.boost_clock_mhz)}"))
    isa = ", ".join(
        f"{f.name}[{'usable' if f.usable else ('present' if f.present else 'absent')}]"
        for f in c.isa_features
    ) or "—"
    add(_line("ISA features", isa))
    add("")

    # Memory
    m = p.memory
    add("MEMORY")
    add(_line("Total / available", f"{_gib(m.total_bytes)} / {_gib(m.available_bytes)}"))
    add(_line("Page size", f"{m.page_size_bytes} B"))
    add(_line("Swap", f"{_yn(m.swap_present)} ({_gib(m.swap_total_bytes)})"))
    bw = m.bandwidth
    if bw.measured:
        add(_line("Bandwidth (measured)",
                  f"{bw.gib_per_s} GiB/s  [{bw.method}, confidence: {bw.confidence}]"))
    else:
        add(_line("Bandwidth", f"not measured ({bw.method})"))
    add("")

    # Integrated GPU
    g = p.integrated_gpu
    add("INTEGRATED GPU")
    if g.present:
        add(_line("Vendor / model", f"{g.vendor} — {g.model}"))
        add(_line("Compute APIs", ", ".join(g.compute_apis) or "none detected"))
        add(_line("Usable by a backend", _yn(g.usable)))
        if g.allocation_limit_bytes:
            add(_line("Reported VRAM carve-out", _gib(g.allocation_limit_bytes)))
    else:
        add(_line("Present", "no"))
    if g.note:
        add(_line("  note", g.note, width=24))
    add("")

    # Other GPUs
    if p.other_gpus:
        add("OTHER GPUs (detected)")
        for og in p.other_gpus:
            scope = "in scope" if og.in_scope else "OUT OF SCOPE"
            add(_line(f"{og.kind}", f"{og.vendor} — {og.model}  [{scope}]"))
        add("")

    # NPU
    n = p.npu
    add("NPU")
    if n.present:
        add(_line("Vendor family", n.vendor_family or "unknown"))
        add(_line("Driver version", n.driver_version or "unknown"))
        add(_line("EP can target it", _yn(n.execution_provider_can_target)))
        add(_line("Usable", _yn(n.usable)))
    else:
        add(_line("Present", "no"))
    if n.note:
        add(_line("  note", n.note, width=24))
    add("")

    # Disk
    d = p.disk
    add("DISK (model/index volume)")
    add(_line("Path", d.path))
    add(_line("Free space", _gib(d.free_bytes)))
    add(_line("Storage class", d.storage_class))
    add(_line("mmap viable", _yn(d.mmap_viable)))
    if d.note:
        add(_line("  note", d.note, width=24))
    add("")

    # Thermal
    t = p.thermal
    add("THERMAL")
    add(_line("Sensors available", _yn(t.sensors_available)))
    add(_line("Throttle sensors", _yn(t.throttle_sensors_available)))
    if t.sources:
        add(_line("Sources", ", ".join(t.sources[:8]) + (" …" if len(t.sources) > 8 else "")))
    add("")

    # Backends
    add("INFERENCE BACKENDS")
    for b in p.backends:
        status = f"installed v{b.version}" if b.installed else "not installed"
        add(_line(b.name.split(" (")[0], status))
        if b.installed and b.execution_providers:
            add(_line("  providers", ", ".join(b.execution_providers), width=24))
    add("")

    # Compute targets
    add("COMPUTE TARGETS")
    if p.usable_compute_targets:
        add("  Usable (provisional preference order):")
        for tgt in p.usable_compute_targets:
            add(_line(f"  #{tgt.preference_rank} {tgt.name}", tgt.note, width=22))
    else:
        add("  Usable: NONE (no backend can drive any target yet)")
    add("  All detected:")
    for tgt in p.detected_compute_targets:
        mark = "✓" if tgt.usable else "✗"
        add(_line(f"  {mark} {tgt.name}", tgt.note, width=22))
    add("")

    # Warnings
    if p.warnings:
        add("NOTES & WARNINGS")
        for w in p.warnings:
            add(f"  • {w}")
        add("")

    add("=" * 68)
    return "\n".join(out)
