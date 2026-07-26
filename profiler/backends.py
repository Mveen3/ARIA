"""Installed-backend and execution-provider detection (Architecture §8, §19).

This module answers one question: *which inference/encoder engines are actually
installed on this host, and what compute targets can they drive?* The answer is
the linchpin of honest reporting — the ISA rule and accelerator rule (§10) both
say a capability is only "usable" if some installed backend can exploit it.

Phase 1 ships no backends of its own; the mandatory GGUF backend and optional
plugins land in Phase 4+. So on a clean Phase-1 install this correctly reports
"no backends installed", and the profile downstream shows ISA features and the
iGPU as present-but-unusable rather than pretending they are ready.
"""

from __future__ import annotations

from .models import BackendInfo
from .util import module_installed

# The backend catalogue mirrors the Backend Abstraction table (§19). Each entry
# maps a role to a Python module we can detect without importing heavy state.
_CATALOGUE = [
    {
        "name": "llama.cpp (portable GGUF backend)",
        "module": "llama_cpp",
        "role": "generation",
        "note": "Mandatory backend (§19). CPU SIMD + optional iGPU (Vulkan/SYCL).",
    },
    {
        "name": "OpenVINO (Intel-oriented IR backend)",
        "module": "openvino",
        "role": "generation",
        "note": "Optional plugin. Intel CPU/iGPU/NPU via IR.",
    },
    {
        "name": "ONNX Runtime (encoder EP backend)",
        "module": "onnxruntime",
        "role": "encoder",
        "note": "Optional plugin. Embedding/reranking via execution providers.",
    },
]


def _onnxruntime_providers() -> tuple[str, ...]:
    """Best-effort list of ONNX Runtime execution providers, if importable."""
    try:
        import onnxruntime as ort  # noqa: PLC0415 (import is intentionally lazy)

        return tuple(ort.get_available_providers())
    except Exception:  # pragma: no cover - defensive; ORT import can fail many ways
        return ()


def detect_backends() -> tuple[BackendInfo, ...]:
    """Detect installed backends and their execution providers."""
    results: list[BackendInfo] = []
    for entry in _CATALOGUE:
        installed, version = module_installed(entry["module"])
        providers: tuple[str, ...] = ()
        if installed and entry["module"] == "onnxruntime":
            providers = _onnxruntime_providers()
        results.append(
            BackendInfo(
                name=entry["name"],
                module=entry["module"],
                installed=installed,
                version=version,
                role=entry["role"],
                execution_providers=providers,
                note=entry["note"],
            )
        )
    return tuple(results)


def any_cpu_backend_installed(backends: tuple[BackendInfo, ...]) -> bool:
    """True if some installed backend can run on the CPU.

    Every backend in the catalogue has a CPU path, so this is simply "any
    backend installed". It gates whether CPU ISA features are reported usable.
    """
    return any(b.installed for b in backends)


def gpu_capable_backends(backends: tuple[BackendInfo, ...]) -> tuple[str, ...]:
    """Names of installed backends that can, in principle, target a GPU/accelerator."""
    names: list[str] = []
    for b in backends:
        if not b.installed:
            continue
        if b.module in ("llama_cpp", "openvino"):
            names.append(b.name)
        elif b.module == "onnxruntime":
            # Any non-CPU execution provider implies accelerator capability.
            if any(p != "CPUExecutionProvider" for p in b.execution_providers):
                names.append(b.name)
    return tuple(names)
