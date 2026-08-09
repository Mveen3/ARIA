"""Compute-target normalization (Architecture §11).

The Capability Profile carries "a normalized list of usable compute targets in
measured-preference order" (§11). Two subtleties Phase 1 handles honestly:

  1. *Usable* is governed by the backend inventory, not by silicon presence
     (ISA rule + accelerator rule, §10). A CPU ISA path or an iGPU is only a
     usable target if some installed backend can drive it. On a clean Phase-1
     install (no backends yet) the usable list is legitimately empty, and we say
     so loudly rather than inventing capability.

  2. *Preference order* is provisional here and finalized by measurement in
     setup. The heuristic order is discrete GPU → integrated GPU → NPU → CPU:
     a device with its own matrix throughput wins both phases when it can hold
     the model, and the CPU is the fallback that always works.
"""

from __future__ import annotations

from .backends import any_cpu_backend_installed, gpu_capable_backends
from .models import BackendInfo, ComputeTarget, CPUInfo, GPUInfo, NPUInfo


def _best_cpu_isa_label(cpu: CPUInfo) -> str:
    """Pick the strongest present ISA path for a human-readable target name."""
    present = {f.name for f in cpu.isa_features if f.present}
    for name in ("AMX", "AVX-512", "AVX2", "NEON", "SVE2", "SVE"):
        if name in present:
            return f"CPU ({name})"
    return "CPU"


def build_compute_targets(
    cpu: CPUInfo,
    integrated_gpu: GPUInfo,
    npu: NPUInfo,
    backends: tuple[BackendInfo, ...],
    *,
    other_gpus: tuple[GPUInfo, ...] = (),
) -> tuple[tuple[ComputeTarget, ...], tuple[ComputeTarget, ...]]:
    """Return (detected_targets, usable_targets).

    ``detected_targets`` lists every candidate with an honest ``usable`` flag and
    a reason. ``usable_targets`` is that list filtered to usable ones, in
    provisional preference order.
    """
    cpu_backends = tuple(b.name for b in backends if b.installed)
    cpu_usable = any_cpu_backend_installed(backends)
    gpu_backends = gpu_capable_backends(backends)

    targets: list[ComputeTarget] = []

    # --- CPU target (always present; usable iff a backend can run on it) ------
    targets.append(
        ComputeTarget(
            name=_best_cpu_isa_label(cpu),
            kind="cpu",
            usable=cpu_usable,
            backends=cpu_backends,
            preference_rank=None,
            note=(
                "Universal fallback; used when no GPU can hold the model."
                if cpu_usable
                else "Present but unusable: no inference backend installed."
            ),
        )
    )

    # --- GPU targets: discrete first, then integrated -------------------------
    for gpu in (*other_gpus, integrated_gpu):
        if not gpu.present:
            continue
        gpu_usable = bool(gpu_backends) and bool(gpu.compute_apis)
        if gpu_usable:
            note = ("Preferred generation device: private VRAM and dedicated matrix "
                    "throughput." if gpu.kind == "discrete" else
                    "Usable for generation; shares system RAM with the CPU.")
        elif not gpu.compute_apis:
            note = "Present but unusable: no GPU compute API (Vulkan/CUDA/OpenCL) available."
        else:
            note = "Present but unusable: no installed backend targets it."
        api = gpu.compute_apis[0] if gpu.compute_apis else "no API"
        label = "dGPU" if gpu.kind == "discrete" else "iGPU"
        targets.append(
            ComputeTarget(
                name=f"{label} {gpu.model or gpu.vendor} ({api})".strip(),
                kind="dgpu" if gpu.kind == "discrete" else "igpu",
                usable=gpu_usable,
                backends=gpu_backends,
                preference_rank=None,
                note=note,
            )
        )

    # --- NPU target -----------------------------------------------------------
    if npu.present:
        npu_usable = npu.execution_provider_can_target
        targets.append(
            ComputeTarget(
                name=f"NPU ({npu.vendor_family})" if npu.vendor_family else "NPU",
                kind="npu",
                usable=npu_usable,
                backends=(),
                preference_rank=None,
                note=(
                    "Usable via installed NPU execution provider."
                    if npu_usable
                    else "Present but unusable: no NPU execution provider installed (Phase 8)."
                ),
            )
        )

    usable = [t for t in targets if t.usable]
    usable.sort(key=_provisional_priority)
    # Stamp provisional ranks onto the usable list.
    usable_ranked = tuple(
        ComputeTarget(
            name=t.name, kind=t.kind, usable=t.usable, backends=t.backends,
            execution_providers=t.execution_providers, preference_rank=i + 1,
            note=t.note + " [provisional order; confirmed by measurement in setup]",
        )
        for i, t in enumerate(usable)
    )
    return tuple(targets), usable_ranked


def _provisional_priority(target: ComputeTarget) -> int:
    """Heuristic ordering pending real measurement.

    Discrete GPU first (its own VRAM and matrix units), then the integrated GPU,
    then an NPU, then the CPU as the device that always works. Setup measures the
    top candidate against the CPU and records which actually won.
    """
    return {"dgpu": 0, "igpu": 1, "npu": 2, "cpu": 3}.get(target.kind, 4)
