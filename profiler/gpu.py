"""GPU detection (Architecture §10, Integrated GPU row + accelerator rule).

ARIA's whole memory model is built around the *integrated* GPU, which shares
system RAM at shared bandwidth (§5, Unified Memory Budget). So the primary job
here is to find the iGPU, its vendor, and which compute APIs are actually
available to drive it.

Two honesty rules are enforced:

  * Accelerator rule (§10): a GPU is only *usable* if an installed backend /
    execution provider can target it. Detecting a Vulkan loader on disk is not
    the same as having a backend that uses it — so ``usable`` is decided by the
    orchestrator from the backend inventory, not from API presence.
  * Discrete GPUs are detected and reported truthfully but flagged
    ``in_scope=False``: they have private VRAM and fall outside ARIA's
    unified-memory design (a discrete-GPU path is not part of this architecture).

Linux detection uses sysfs (``/sys/class/drm``) for reliable PCI vendor/device
ids, enriched with ``lspci`` for human-readable model names. Other platforms get
a best-effort result rather than a guess.
"""

from __future__ import annotations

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
    if glob.glob("/usr/lib/**/libze_loader.so*", recursive=True) \
            or glob.glob("/usr/lib*/libze_loader.so*"):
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
        if vendor == "NVIDIA":
            kind = "discrete"
        elif vendor == "Intel":
            kind = "integrated"  # Intel discrete Arc is rare; note the heuristic below
        elif vendor == "AMD":
            kind, alloc_limit = _classify_amd(sysfs_dev, model)
        else:
            kind = "unknown"

        note = ""
        if vendor == "Intel" and kind == "integrated":
            note = "Assumed integrated (Intel discrete GPUs are uncommon); verify if Arc dGPU."
        if kind == "discrete":
            note = "Discrete GPU with private VRAM — out of scope for ARIA's unified-memory model."

        gpus.append(
            GPUInfo(
                present=True,
                kind=kind,
                vendor=vendor,
                model=re.sub(r"\s+", " ", model).strip(),
                compute_apis=compute_apis if kind != "discrete" else (),
                allocation_limit_bytes=alloc_limit,
                usable=False,          # upgraded by the orchestrator from backend inventory
                in_scope=(kind == "integrated"),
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
