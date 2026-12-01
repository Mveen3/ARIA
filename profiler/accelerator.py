"""Accelerator enumeration — what can this machine actually run a model on?

``gpu.py`` answers "what silicon is in this box" from sysfs. This module answers
the question that decides throughput: **which devices the installed inference
backend has registered, and how much memory each one really has free right
now**. Those are different questions, and only the second one can pick a device.

Two things force this to run in a subprocess:

  * ggml enumerates and *fixes* its device list when the shared library loads,
    so the visible-device environment variable has to be set before the import.
    A parent that has already imported llama.cpp can no longer change its mind.
  * the enumeration prints a backend banner straight to fd 2, and a child
    process is the cleanest place to capture that banner — it carries the
    ``uma`` flag, which is the honest way to tell an integrated GPU (sharing
    system RAM) from a discrete one (with its own VRAM).

The result feeds :mod:`inference.devices`, which turns it into a choice.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass, field

# One device line of the Vulkan banner:
#   ggml_vulkan: 1 = <Device Name> (<Vendor>) | uma: 0 | fp16: 1 | …
_VK_LINE = re.compile(r"ggml_vulkan:\s*(\d+)\s*=\s*(.+?)\s*\|\s*uma:\s*(\d)")

# Model/description fragments that mean "this GPU shares system RAM".
_IGPU_HINTS = (
    "radeon graphics", "radeon 7", "radeon 6", "vega", "phoenix", "hawkpoint",
    "uhd graphics", "iris", "intel(r) graphics", "apple m", "adreno", "mali",
)

_PROBE = r"""
import ctypes, json, sys
try:
    import llama_cpp.llama_cpp as C
except Exception as exc:
    print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
    raise SystemExit(0)

lib = C._lib
load_all = getattr(lib, "ggml_backend_load_all", None)
if load_all is not None:
    load_all.argtypes = []
    load_all.restype = None
    load_all()
C.llama_backend_init()
lib.ggml_backend_dev_count.restype = ctypes.c_size_t
lib.ggml_backend_dev_get.restype = ctypes.c_void_p
lib.ggml_backend_dev_get.argtypes = [ctypes.c_size_t]
for fn in ("ggml_backend_dev_name", "ggml_backend_dev_description"):
    getattr(lib, fn).restype = ctypes.c_char_p
    getattr(lib, fn).argtypes = [ctypes.c_void_p]
lib.ggml_backend_dev_type.restype = ctypes.c_int
lib.ggml_backend_dev_type.argtypes = [ctypes.c_void_p]
lib.ggml_backend_dev_memory.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]

out = []
for i in range(lib.ggml_backend_dev_count()):
    dev = lib.ggml_backend_dev_get(i)
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    lib.ggml_backend_dev_memory(dev, ctypes.byref(free), ctypes.byref(total))
    out.append({
        "registry_index": i,
        "name": lib.ggml_backend_dev_name(dev).decode(),
        "description": lib.ggml_backend_dev_description(dev).decode(),
        "type": lib.ggml_backend_dev_type(dev),
        "free_bytes": free.value,
        "total_bytes": total.value,
    })
print(json.dumps({"devices": out, "gpu_offload": bool(C.llama_supports_gpu_offload())}))
"""


@dataclass(frozen=True)
class Accelerator:
    """One compute device the inference backend can actually target."""

    backend: str                 # "Vulkan" | "CUDA" | "Metal" | "CPU" | …
    device_index: int            # index WITHIN that backend (what pinning uses)
    name: str                    # ggml device name, e.g. "Vulkan1"
    description: str             # human name as the backend reports it
    kind: str                    # "discrete" | "integrated" | "cpu"
    total_bytes: int
    free_bytes: int
    unified_memory: bool         # shares system RAM with the CPU
    note: str = ""

    @property
    def is_gpu(self) -> bool:
        return self.kind in ("discrete", "integrated")

    def env(self) -> dict[str, str]:
        """Environment that makes this device the ONLY one the backend sees.

        Pinning by index inside llama.cpp is fragile: the library filters its
        device list (it hides integrated GPUs when a discrete one exists), so
        ``main_gpu=1`` can be rejected as out of range on a machine that plainly
        has two GPUs. Making a single device visible sidesteps the filter — the
        chosen device is then always index 0.
        """
        if self.backend == "Vulkan":
            return {"GGML_VK_VISIBLE_DEVICES": str(self.device_index)}
        if self.backend == "CUDA":
            return {"CUDA_VISIBLE_DEVICES": str(self.device_index)}
        if self.backend == "ROCm":
            return {"HIP_VISIBLE_DEVICES": str(self.device_index)}
        return {}

    def to_dict(self) -> dict:
        return {
            "backend": self.backend, "device_index": self.device_index,
            "name": self.name, "description": self.description, "kind": self.kind,
            "total_bytes": self.total_bytes, "free_bytes": self.free_bytes,
            "unified_memory": self.unified_memory, "note": self.note,
        }


@dataclass
class AcceleratorSurvey:
    devices: tuple[Accelerator, ...] = ()
    backend_supports_offload: bool = False
    error: str = ""
    banner: tuple[str, ...] = field(default_factory=tuple)

    @property
    def gpus(self) -> tuple[Accelerator, ...]:
        return tuple(d for d in self.devices if d.is_gpu)

    @property
    def discrete(self) -> tuple[Accelerator, ...]:
        return tuple(d for d in self.devices if d.kind == "discrete")

    @property
    def integrated(self) -> tuple[Accelerator, ...]:
        return tuple(d for d in self.devices if d.kind == "integrated")

    def to_dict(self) -> dict:
        return {
            "devices": [d.to_dict() for d in self.devices],
            "backend_supports_offload": self.backend_supports_offload,
            "error": self.error,
        }


def _backend_of(device_name: str) -> str:
    """'Vulkan1' → 'Vulkan'; 'CUDA0' → 'CUDA'; 'CPU' → 'CPU'."""
    match = re.match(r"([A-Za-z]+)", device_name)
    return match.group(1) if match else device_name


def _index_of(device_name: str) -> int:
    match = re.search(r"(\d+)$", device_name)
    return int(match.group(1)) if match else 0


def _looks_integrated(description: str) -> bool:
    low = description.lower()
    return any(hint in low for hint in _IGPU_HINTS)


def _classify(entry: dict, uma_by_index: dict[int, bool]) -> tuple[str, bool]:
    """Return (kind, unified_memory) for one ggml device entry."""
    name = entry["name"]
    description = entry.get("description", "").casefold()
    software = ("llvmpipe", "lavapipe", "swiftshader", "software rasterizer")
    if entry["type"] == 0 or name.upper() == "CPU" or any(tag in description for tag in software):
        return "cpu", True

    index = _index_of(name)
    uma = uma_by_index.get(index)
    if uma is None:
        # No banner (non-Vulkan backend): fall back to the model name, then to
        # the device-type ordering, where the lowest non-CPU type is the
        # discrete class in every ggml build we support.
        integrated = _looks_integrated(entry["description"]) or entry["type"] > 1
        return ("integrated" if integrated else "discrete"), integrated
    return ("integrated" if uma else "discrete"), bool(uma)


def _parse_banner(stderr: str) -> tuple[dict[int, bool], tuple[str, ...]]:
    uma: dict[int, bool] = {}
    lines: list[str] = []
    for line in stderr.splitlines():
        match = _VK_LINE.search(line)
        if match:
            uma[int(match.group(1))] = match.group(3) == "1"
            lines.append(line.strip())
    return uma, tuple(lines)


def survey_accelerators(*, timeout: float = 90.0) -> AcceleratorSurvey:
    """Enumerate every device the installed inference backend can target."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE],
            capture_output=True, text=True, timeout=timeout, check=False,
            # An explicitly empty value would hide every Vulkan device; unset it
            # so the survey sees the machine as it really is.
            env=_clean_env(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return AcceleratorSurvey(error=f"device probe failed: {exc}")

    uma_by_index, banner = _parse_banner(proc.stderr or "")
    payload: dict = {}
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
    if not payload:
        detail = (proc.stderr or "").strip().splitlines()
        return AcceleratorSurvey(
            error="no inference backend available"
                  + (f": {detail[-1]}" if detail else ""),
            banner=banner)
    if payload.get("error"):
        return AcceleratorSurvey(error=payload["error"], banner=banner)

    devices: list[Accelerator] = []
    for entry in payload.get("devices", []):
        kind, uma = _classify(entry, uma_by_index)
        name = entry["name"]
        devices.append(Accelerator(
            backend=_backend_of(name),
            device_index=_index_of(name),
            name=name,
            description=entry["description"],
            kind=kind,
            total_bytes=int(entry["total_bytes"]),
            free_bytes=int(entry["free_bytes"]),
            unified_memory=uma,
        ))
    return AcceleratorSurvey(
        devices=tuple(devices),
        backend_supports_offload=bool(payload.get("gpu_offload")),
        banner=banner,
    )


def _clean_env() -> dict[str, str]:
    import os

    env = dict(os.environ)
    for key in ("GGML_VK_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        env.pop(key, None)
    return env
