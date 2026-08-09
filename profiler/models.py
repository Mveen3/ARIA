"""Capability Profile data model (Architecture §10–§11).

Invariant (§11): the Capability Profile is *immutable once produced*. This is
enforced structurally — every dataclass is ``frozen=True`` and every collection
field is a ``tuple``, so a consumer cannot mutate ground truth after the fact.

The whole tree is plain data (no behaviour beyond serialization helpers), which
keeps it trivially JSON-serializable for logging and for hand-off to the
Calibration Subsystem (Phase 2) and Resource Manager (Phase 3).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "profile.v1"


@dataclass(frozen=True)
class ISAFeature:
    """One CPU instruction-set feature.

    Per the ISA rule (§10) a feature is only *usable* if it is genuinely present
    on this host AND an installed backend can actually use it. A feature present
    but with no backend to exploit it is reported present-but-unusable.
    """

    name: str
    present: bool
    usable: bool
    note: str = ""


@dataclass(frozen=True)
class BandwidthMeasurement:
    """Result of the sustained memory-bandwidth micro-probe (§10, memory-bandwidth rule).

    Bandwidth is first-class because decode throughput on integrated-memory
    hosts is bandwidth-bound. It is *measured*, never inferred from spec sheets.
    """

    measured: bool
    gib_per_s: float | None
    method: str          # e.g. "bytearray-memcpy", "numpy-triad", "unavailable"
    confidence: str      # "high" | "moderate" | "low" | "none"
    note: str = ""


@dataclass(frozen=True)
class CPUInfo:
    vendor: str
    model: str
    architecture: str
    physical_cores: int | None
    logical_cores: int | None
    base_clock_mhz: float | None
    boost_clock_mhz: float | None
    isa_features: tuple[ISAFeature, ...] = ()


@dataclass(frozen=True)
class MemoryInfo:
    total_bytes: int
    available_bytes: int
    page_size_bytes: int
    swap_present: bool
    swap_total_bytes: int
    bandwidth: BandwidthMeasurement


@dataclass(frozen=True)
class GPUInfo:
    """A detected GPU — integrated or discrete, both of them in scope.

    An earlier design treated only the integrated GPU as usable, on the theory
    that ARIA's memory model is a single unified pool. That reasoning excluded
    the fastest device in most gaming and workstation laptops. Both kinds are
    now first-class; they differ in *where* their memory comes from, which is
    what ``unified_memory`` records:

      * integrated — carves its working set out of system RAM, so offloading
        charges the same budget the CPU path would have used;
      * discrete — has private VRAM, a separate ceiling that bounds how much of
        the model can live on the device (see :mod:`inference.devices`).
    """

    present: bool
    kind: str                       # "integrated" | "discrete" | "unknown"
    vendor: str
    model: str
    compute_apis: tuple[str, ...] = ()   # APIs detected as available on this host
    allocation_limit_bytes: int | None = None
    vram_total_bytes: int | None = None  # private VRAM (discrete); None if shared
    usable: bool = False            # an installed backend/EP can target it (accelerator rule)
    in_scope: bool = True
    note: str = ""

    @property
    def unified_memory(self) -> bool:
        return self.kind != "discrete"


@dataclass(frozen=True)
class NPUInfo:
    present: bool
    vendor_family: str = ""
    driver_version: str = ""
    execution_provider_can_target: bool = False
    usable: bool = False
    note: str = ""


@dataclass(frozen=True)
class DiskInfo:
    path: str
    free_bytes: int
    storage_class: str              # "ssd" | "hdd" | "unknown"
    mmap_viable: bool
    note: str = ""


@dataclass(frozen=True)
class ThermalInfo:
    sensors_available: bool
    throttle_sensors_available: bool
    sources: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class BackendInfo:
    """An inference/encoder backend and its execution providers (§8, §19).

    Phase 1 only *detects* backends; it loads nothing. The mandatory GGUF
    backend and optional plugins arrive in Phase 4+. Their absence here is what
    drives the honest present-but-unusable reporting of ISA features and
    accelerators.
    """

    name: str
    module: str
    installed: bool
    version: str = ""
    role: str = ""                  # "generation" | "encoder" | "multi"
    execution_providers: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class ComputeTarget:
    """A physical execution resource plus the backends that can drive it (§11).

    ``preference_rank`` here is *provisional*: a heuristic ordering. The
    measured-preference order is finalized by the Calibration Subsystem in
    Phase 2, which is why the Profiler labels this explicitly.
    """

    name: str
    kind: str                       # "cpu" | "igpu" | "npu"
    usable: bool
    backends: tuple[str, ...] = ()
    execution_providers: tuple[str, ...] = ()
    preference_rank: int | None = None
    note: str = ""


@dataclass(frozen=True)
class PlatformInfo:
    os: str
    os_release: str
    architecture: str
    python_version: str


@dataclass(frozen=True)
class CapabilityProfile:
    """The single immutable structure the whole system treats as ground truth (§11).

    Contains every detected field (§10) plus the normalized list of usable
    compute targets in (provisional) preference order and a provisional
    Capability Class label. The class is *finalized* by combining this with the
    Calibration Record in Phase 2.
    """

    schema_version: str
    generated_at: str               # UTC ISO-8601
    provisional_capability_class: str
    class_rationale: str
    platform: PlatformInfo
    cpu: CPUInfo
    memory: MemoryInfo
    integrated_gpu: GPUInfo
    other_gpus: tuple[GPUInfo, ...]
    npu: NPUInfo
    disk: DiskInfo
    thermal: ThermalInfo
    backends: tuple[BackendInfo, ...]
    detected_compute_targets: tuple[ComputeTarget, ...]
    usable_compute_targets: tuple[ComputeTarget, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)

    # ------------------------------------------------------------ accessors
    @property
    def all_gpus(self) -> tuple[GPUInfo, ...]:
        """Every detected GPU, integrated and discrete, in detection order."""
        found = ((self.integrated_gpu,) if self.integrated_gpu.present else ())
        return found + tuple(g for g in self.other_gpus if g.present)

    @property
    def discrete_gpu(self) -> GPUInfo | None:
        """The largest discrete GPU, or None. This is the device ARIA prefers."""
        discrete = [g for g in self.all_gpus if g.kind == "discrete"]
        if not discrete:
            return None
        return max(discrete, key=lambda g: g.vram_total_bytes or 0)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain nested dict (tuples become lists). Fully JSON-safe."""
        return dataclasses.asdict(self)
