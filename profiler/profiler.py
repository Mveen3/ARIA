"""Profiler orchestrator (Architecture §10–§11, Build Order Phase 1).

Runs every detection module, applies the two honesty rules that depend on the
*combination* of hardware presence and installed backends, and assembles the
single immutable Capability Profile.

The "usable upgrade" performed here is the crux of the ISA rule and accelerator
rule (§10): the detection modules report what is physically *present* and leave
``usable=False``; this orchestrator is the one place that knows the backend
inventory, so it is the one place that promotes a present feature to usable.
Keeping that decision in a single location is what makes "never guess" auditable.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone

from . import backends as backends_mod
from .classify import classify
from .compute_targets import build_compute_targets
from .cpu import detect_cpu
from .disk import detect_disk
from .gpu import detect_gpus
from .memory import detect_memory
from .models import (
    SCHEMA_VERSION,
    CapabilityProfile,
    GPUInfo,
    ISAFeature,
    NPUInfo,
)
from .npu import detect_npu
from .platform_info import detect_platform
from .thermal import detect_thermal


def _upgrade_isa_usability(cpu, cpu_backend_installed: bool):
    """Mark present ISA features usable iff a CPU-capable backend is installed."""
    upgraded = []
    for f in cpu.isa_features:
        usable = f.present and cpu_backend_installed
        note = f.note
        if f.present and not cpu_backend_installed:
            note = (note + " " if note else "") + \
                "Present but unusable: no inference backend installed yet."
        upgraded.append(ISAFeature(name=f.name, present=f.present, usable=usable, note=note))
    return dataclasses.replace(cpu, isa_features=tuple(upgraded))


def _upgrade_gpu_usability(gpu: GPUInfo, gpu_backends: tuple[str, ...]) -> GPUInfo:
    """Promote a present GPU to usable iff an installed backend can drive it.

    Discrete cards used to be skipped here and left permanently unusable, which
    is how the fastest device in the machine ended up excluded from planning.
    Both kinds go through the same check now.
    """
    if not gpu.present:
        return gpu
    usable = bool(gpu_backends) and bool(gpu.compute_apis)
    return dataclasses.replace(gpu, usable=usable)


def _upgrade_npu_usability(npu: NPUInfo, npu_ep_available: bool) -> NPUInfo:
    if not npu.present:
        return npu
    usable = npu_ep_available
    return dataclasses.replace(
        npu, execution_provider_can_target=npu_ep_available, usable=usable
    )


def _collect_warnings(profile_parts, *, bandwidth_probe_run: bool = True) -> tuple[str, ...]:
    cpu, memory, igpu, npu, disk, backends, usable_targets, class_label = profile_parts
    warnings: list[str] = []

    if not any(b.installed for b in backends):
        warnings.append(
            "No inference backend installed. This is expected at Phase 1: ISA "
            "features and accelerators are reported present-but-unusable until "
            "the mandatory GGUF backend lands in Phase 4."
        )
    if not usable_targets:
        warnings.append(
            "No usable compute targets yet — nothing can run a model on this host "
            "until a backend is installed."
        )
    if class_label == "below-minimum":
        warnings.append(
            "Host is below ARIA's C0 minimum. The full system would refuse to "
            "start here (§5); the Profiler still reports the facts."
        )
    if not memory.bandwidth.measured:
        # Distinguish "you asked us not to" from "we tried and failed" — the
        # latter is a real host limitation worth acting on, the former is not.
        warnings.append(
            "Memory bandwidth was not probed (--no-bandwidth); the "
            "bandwidth-dependent parts of the profile are unpopulated."
            if not bandwidth_probe_run else
            "Memory bandwidth could not be measured on this host."
        )
    elif memory.bandwidth.confidence == "low":
        warnings.append(
            "Memory-bandwidth probe ran on small buffers (constrained RAM); "
            "treat the figure as a rough lower bound."
        )
    if disk.storage_class == "hdd":
        warnings.append(
            "Model/index volume is a rotational disk; memory-mapped retrieval "
            "will be slow. An SSD is recommended."
        )
    if igpu.present and igpu.kind == "integrated" and not igpu.compute_apis:
        warnings.append(
            "Integrated GPU present but no GPU compute API (Vulkan/OpenCL/SYCL) "
            "was found; the iGPU cannot be used for acceleration as configured."
        )
    return tuple(warnings)


def profile_host(
    *,
    run_bandwidth_probe: bool = True,
    data_path: str | None = None,
) -> CapabilityProfile:
    """Detect the host and return an immutable Capability Profile.

    Args:
        run_bandwidth_probe: run the memory-bandwidth micro-probe (default True).
            Set False for a fast profile that skips the ~sub-second probe.
        data_path: the volume to report disk facts for (defaults to CWD). Later
            phases pass the models/indices directory here.
    """
    platform_info = detect_platform()
    backends = backends_mod.detect_backends()
    cpu_backend_installed = backends_mod.any_cpu_backend_installed(backends)
    gpu_backends = backends_mod.gpu_capable_backends(backends)
    # An NPU execution provider would come from OpenVINO's NPU plugin or an ORT
    # NPU EP. Detecting the specific plugin is a Phase 8 concern; Phase 1 has no
    # NPU backend, so this is conservatively False.
    npu_ep_available = False

    cpu = _upgrade_isa_usability(detect_cpu(), cpu_backend_installed)
    memory = detect_memory(run_bandwidth_probe=run_bandwidth_probe)
    integrated_gpu, _igpu_or_none, other_gpus = detect_gpus()
    integrated_gpu = _upgrade_gpu_usability(integrated_gpu, gpu_backends)
    other_gpus = tuple(_upgrade_gpu_usability(g, gpu_backends) for g in other_gpus)
    npu = _upgrade_npu_usability(detect_npu(), npu_ep_available)
    disk = detect_disk(data_path)
    thermal = detect_thermal()

    detected_targets, usable_targets = build_compute_targets(
        cpu, integrated_gpu, npu, backends, other_gpus=other_gpus
    )

    all_gpus = ((integrated_gpu,) if integrated_gpu.present else ()) + other_gpus
    class_label, class_rationale = classify(cpu, memory, all_gpus)

    warnings = _collect_warnings(
        (cpu, memory, integrated_gpu, npu, disk, backends, usable_targets, class_label),
        bandwidth_probe_run=run_bandwidth_probe,
    )

    return CapabilityProfile(
        schema_version=SCHEMA_VERSION,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        provisional_capability_class=class_label,
        class_rationale=class_rationale,
        platform=platform_info,
        cpu=cpu,
        memory=memory,
        integrated_gpu=integrated_gpu,
        other_gpus=other_gpus,
        npu=npu,
        disk=disk,
        thermal=thermal,
        backends=backends,
        detected_compute_targets=detected_targets,
        usable_compute_targets=usable_targets,
        warnings=warnings,
    )
