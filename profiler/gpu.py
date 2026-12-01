"""GPU detection — which graphics processors this machine physically has.

Every GPU found here is in scope. ARIA prefers a discrete GPU when one exists
(it is usually several times faster than both the iGPU and the CPU), falls back
to the integrated GPU, and only then to the CPU. What differs between them is
memory: an iGPU shares system RAM, a discrete card has its own VRAM ceiling.

One honesty rule survives from the original design and still matters: a GPU is
only *usable* if an installed backend can actually target it. Finding a Vulkan
loader on disk is not the same as having an inference build that uses it, so
``usable`` is decided by the orchestrator from the backend inventory rather than
from API presence. :mod:`profiler.accelerator` goes one step further and asks
the backend itself which devices it registered.

Linux detection uses sysfs (``/sys/class/drm``) for reliable PCI vendor/device
ids, enriched with ``lspci`` for human-readable model names and ``nvidia-smi``
for NVIDIA VRAM. Other platforms get a best-effort result rather than a guess.
"""

from __future__ import annotations

from ctypes.util import find_library
import glob
import platform
import re

from .models import GPUInfo
from .util import GIB, have_command, read_first_line, read_int, run_command


def _read_hex(path: str) -> int | None:
    """Read a sysfs id like '0x1002' (base-16). Returns None if absent/invalid."""
    raw = read_first_line(path)
    if raw is None:
        return None
    try:
        return int(raw, 16)
    except ValueError:
        return None

# PCI vendor ids.
_VENDOR_NAMES = {
    0x10DE: "NVIDIA",
    0x1002: "AMD",
    0x8086: "Intel",
    0x106B: "Apple",
}


def _detect_compute_apis() -> tuple[str, ...]:
    """Which GPU compute-API loaders are present on this host (not yet 'used')."""
    apis: list[str] = []
    # Vulkan
    if have_command("vulkaninfo") or glob.glob("/usr/share/vulkan/icd.d/*.json") \
            or glob.glob("/etc/vulkan/icd.d/*.json"):
        apis.append("Vulkan")
    # OpenCL
    if have_command("clinfo") or glob.glob("/etc/OpenCL/vendors/*.icd"):
        apis.append("OpenCL")
    # Level Zero (Intel oneAPI / SYCL backend)
    if platform.system() == "Linux" and (
            find_library("ze_loader") or glob.glob("/usr/lib/*-linux-gnu/libze_loader.so*")
            or glob.glob("/usr/lib*/libze_loader.so*")):
        apis.append("Level Zero (SYCL)")
    # Platform-native APIs
    system = platform.system()
    if system == "Darwin":
        apis.append("Metal")
    if system == "Windows":
        apis.append("DirectML")
    return tuple(apis)


def _lspci_models() -> list[str]:
    """Human-readable VGA/3D controller descriptions from lspci, if present."""
    out = run_command(["lspci"])
    if not out:
        return []
    models = []
    for line in out.splitlines():
        if re.search(r"VGA compatible controller|3D controller|Display controller", line):
            # Strip the "01:00.0 VGA compatible controller: " prefix.
            models.append(line.split(":", 2)[-1].strip())
    return models


def _nvidia_vram_bytes() -> int | None:
    """Total VRAM of the first NVIDIA GPU, via nvidia-smi (None if unavailable).

    NVIDIA does not publish VRAM size through sysfs the way amdgpu does, and the
    number matters: it decides how much of the model can be offloaded.
    """
    out = run_command(["nvidia-smi", "--query-gpu=memory.total",
                       "--format=csv,noheader,nounits"])
    if not out:
        return None
    first = out.strip().splitlines()[0].strip()
    try:
        return int(float(first)) * 1024 * 1024      # nvidia-smi reports MiB
    except ValueError:
        return None


def _classify_amd(sysfs_dev: str, model: str) -> tuple[str, int | None]:
    """AMD can be an integrated APU or a discrete Radeon. Use VRAM size + name."""
    vram = read_int(f"{sysfs_dev}/mem_info_vram_total")
    name = model.lower()
    # Discrete Radeon families carry a lot of dedicated VRAM; integrated APUs
    # carve a small amount from system RAM.
    if vram is not None and vram > 4 * GIB:
        return "discrete", vram
    if any(tok in name for tok in ("rx ", "radeon pro", "instinct", "w6", "w7")):
        return "discrete", vram
    return "integrated", vram


# Tokens that identify which vendor an lspci controller line belongs to.
_VENDOR_TOKENS = {
    "NVIDIA": ("nvidia", "geforce"),
    # Note: no bare "ati" — it is a substring of "CorporATIon" (NVIDIA lines).
    "AMD": ("advanced micro devices", "amd", "[amd/ati]", "radeon"),
    "Intel": ("intel",),
    "Apple": ("apple",),
}


def _match_model(vendor_name: str, models: list[str]) -> str:
    """Return the lspci controller description that belongs to `vendor_name`."""
    tokens = _VENDOR_TOKENS.get(vendor_name, (vendor_name.lower(),))
    for m in models:
        low = m.lower()
        if any(tok in low for tok in tokens):
            return m
    return ""


def _detect_linux() -> list[GPUInfo]:
    compute_apis = _detect_compute_apis()
    models = _lspci_models()
    gpus: list[GPUInfo] = []

    for render_node in sorted(glob.glob("/sys/class/drm/renderD*")):
        sysfs_dev = f"{render_node}/device"
        vendor_id = _read_hex(f"{sysfs_dev}/vendor")
        device_id = _read_hex(f"{sysfs_dev}/device")
        if vendor_id is None:
            continue
        vendor = _VENDOR_NAMES.get(vendor_id, f"0x{vendor_id:04x}")
        model = _match_model(vendor, models) or f"{vendor} GPU (device 0x{device_id:04x})" \
            if device_id else f"{vendor} GPU"

        alloc_limit: int | None = None
        vram: int | None = None
        if vendor == "NVIDIA":
            kind = "discrete"
            vram = _nvidia_vram_bytes()
        elif vendor == "Intel":
            kind = "integrated"  # Intel discrete Arc is rare; note the heuristic below
        elif vendor == "AMD":
            kind, alloc_limit = _classify_amd(sysfs_dev, model)
            if kind == "discrete":
                vram = alloc_limit
        else:
            kind = "unknown"

        note = ""
        if vendor == "Intel" and kind == "integrated":
            note = "Assumed integrated (Intel discrete GPUs are uncommon); verify if Arc dGPU."
        if kind == "discrete":
            size = f"{vram / GIB:.1f} GiB VRAM" if vram else "VRAM size unknown"
            note = f"Discrete GPU ({size}) — ARIA's preferred generation device."

        gpus.append(
            GPUInfo(
                present=True,
                kind=kind,
                vendor=vendor,
                model=re.sub(r"\s+", " ", model).strip(),
                compute_apis=compute_apis,
                allocation_limit_bytes=alloc_limit,
                vram_total_bytes=vram,
                usable=False,          # upgraded by the orchestrator from backend inventory
                in_scope=True,
                note=note,
            )
        )
    return gpus


def _detect_generic() -> list[GPUInfo]:
    """Best-effort non-Linux detection: report unknown rather than guess."""
    apis = _detect_compute_apis()
    # We can at least surface that an integrated GPU is *likely* on Apple Silicon.
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return [
            GPUInfo(
                present=True,
                kind="integrated",
                vendor="Apple",
                model="Apple Silicon integrated GPU",
                compute_apis=apis,
                usable=False,
                in_scope=True,
                note="Detected from platform; detailed enumeration not implemented on this OS.",
            )
        ]
    return []


def detect_gpus() -> tuple[GPUInfo, GPUInfo | None, tuple[GPUInfo, ...]]:
    """Detect GPUs.

    Returns ``(integrated, integrated_or_none, others)`` where:
      * the first item is always a GPUInfo for the iGPU slot (an absent
        placeholder if none was found, so downstream never dereferences None),
      * the second is the same iGPU or None (convenience for logic that cares),
      * ``others`` holds any additional GPUs (discrete, or a second iGPU).
    """
    detected = _detect_linux() if platform.system() == "Linux" else _detect_generic()

    integrated = next((g for g in detected if g.kind == "integrated"), None)
    if integrated is None:
        placeholder = GPUInfo(
            present=False,
            kind="integrated",
            vendor="",
            model="",
            note="No integrated GPU detected (or not enumerable on this OS).",
        )
        others = tuple(detected)
        return placeholder, None, others

    others = tuple(g for g in detected if g is not integrated)
    return integrated, integrated, others
