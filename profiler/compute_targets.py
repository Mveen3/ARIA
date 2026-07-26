"""Compute-target normalization (Architecture §11).

The Capability Profile carries "a normalized list of usable compute targets in
measured-preference order" (§11). Two subtleties Phase 1 handles honestly:

  1. *Usable* is governed by the backend inventory, not by silicon presence
     (ISA rule + accelerator rule, §10). A CPU ISA path or an iGPU is only a
     usable target if some installed backend can drive it. On a clean Phase-1
     install (no backends yet) the usable list is legitimately empty, and we say
     so loudly rather than inventing capability.

  2. *Measured-preference order* is finalized by the Calibration Subsystem in
     Phase 2. Phase 1 can only offer a **provisional** heuristic ordering, so
     every target's ``preference_rank`` is labelled as provisional and the
     ordering follows the spec's routing intuition (§15): for the bandwidth-
     bound decode phase the CPU is the safe default; the iGPU is preferred for
     the compute-bound prefill once a backend can drive it.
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
                "Universal fallback; preferred for bandwidth-bound decode (§15)."
                if cpu_usable
                else "Present but unusable: no inference backend installed yet (Phase 4)."
            ),
        )
    )

    # --- Integrated GPU target ------------------------------------------------
    if integrated_gpu.present:
        igpu_usable = bool(gpu_backends) and bool(integrated_gpu.compute_apis)
        if igpu_usable:
            note = "Preferred for compute-bound prefill (§15)."
        elif not integrated_gpu.compute_apis:
            note = "Present but unusable: no GPU compute API (Vulkan/OpenCL/SYCL) available."
        else:
            note = "Present but unusable: no installed backend targets it (Phase 4/8)."
        api = integrated_gpu.compute_apis[0] if integrated_gpu.compute_apis else "no API"
        targets.append(
            ComputeTarget(
                name=f"iGPU ({api})",
                kind="igpu",
                usable=igpu_usable,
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
            note=t.note + " [provisional order; finalized by Calibration, Phase 2]",
        )
        for i, t in enumerate(usable)
    )
    return tuple(targets), usable_ranked


def _provisional_priority(target: ComputeTarget) -> int:
    """Heuristic ordering pending real measurement (§15 routing intuition).

    CPU first as the safe, universal, decode-friendly default; iGPU next; NPU
    last (most conditional). Calibration replaces this with measured order.
    """
    return {"cpu": 0, "igpu": 1, "npu": 2}.get(target.kind, 3)
