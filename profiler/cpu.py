"""CPU detection (CPU row, plus the ISA rule).

Reports vendor, model, core counts, clocks and the ISA feature set. The ISA
rule is enforced here in two steps:

  * *present* is decided purely from what the OS reports for THIS host
    (``/proc/cpuinfo`` flags on Linux; best-effort elsewhere). Nothing is
    inferred from the CPU family or marketing tier.
  * *usable* is decided by the caller (the profiler orchestrator) by combining
    ``present`` with whether an installed backend can exploit it. This module
    marks everything ``usable=False`` and the orchestrator upgrades it; that
    keeps the "no guessing" boundary crisp.
"""

from __future__ import annotations

import platform
import re

import psutil

from .models import CPUInfo, ISAFeature
from .util import read_int, read_text

# Canonical feature -> the set of raw OS flag tokens that imply it. We report a
# small, decision-relevant set (the same set named).
_X86_FEATURE_FLAGS = {
    "AVX2": {"avx2"},
    "AVX-512": {
        "avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512cd",
        "avx512vnni", "avx512_vnni",
    },
    "AMX": {"amx_tile", "amx_bf16", "amx_int8"},
}
_ARM_FEATURE_FLAGS = {
    "NEON": {"neon", "asimd"},
    "SVE": {"sve"},
    "SVE2": {"sve2"},
}


def _linux_cpu_flags() -> set[str]:
    text = read_text("/proc/cpuinfo") or ""
    for line in text.splitlines():
        if line.lower().startswith("flags") or line.lower().startswith("features"):
            _, _, rest = line.partition(":")
            return set(rest.split())
    return set()


def _linux_model_vendor() -> tuple[str, str]:
    text = read_text("/proc/cpuinfo") or ""
    model = vendor = ""
    for line in text.splitlines():
        key, _, val = line.partition(":")
        key = key.strip().lower()
        val = val.strip()
        if key == "model name" and not model:
            model = val
        elif key in ("vendor_id", "cpu implementer") and not vendor:
            vendor = val
    return model, vendor


def _linux_clocks() -> tuple[float | None, float | None]:
    """(base_mhz, boost_mhz) from cpufreq sysfs when available."""
    base_khz = read_int("/sys/devices/system/cpu/cpu0/cpufreq/base_frequency")
    max_khz = read_int("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
    base = base_khz / 1000 if base_khz else None
    boost = max_khz / 1000 if max_khz else None
    return base, boost


def _detect_isa_features() -> tuple[ISAFeature, ...]:
    system = platform.system()
    machine = platform.machine().lower()
    features: list[ISAFeature] = []

    if system == "Linux":
        flags = _linux_cpu_flags()
        if machine in ("x86_64", "amd64", "i386", "i686"):
            table = _X86_FEATURE_FLAGS
        elif machine.startswith("aarch64") or machine.startswith("arm"):
            table = _ARM_FEATURE_FLAGS
        else:
            table = {}
        for name, tokens in table.items():
            present = bool(tokens & flags)
            features.append(ISAFeature(name=name, present=present, usable=False))
        return tuple(features)

    # Non-Linux: we cannot read a reliable per-host flag list cheaply, so we
    # report the decision-relevant features as unknown/absent with a clear note
    # rather than guessing from the CPU model (would violate the ISA rule).
    names = ["AVX2", "AVX-512", "AMX"] if "arm" not in machine else ["NEON", "SVE"]
    for name in names:
        features.append(
            ISAFeature(
                name=name,
                present=False,
                usable=False,
                note="ISA flags not enumerated on this OS; reported conservatively.",
            )
        )
    return tuple(features)


def detect_cpu() -> CPUInfo:
    system = platform.system()
    model = vendor = ""
    base = boost = None

    if system == "Linux":
        model, vendor = _linux_model_vendor()
        base, boost = _linux_clocks()

    if not model:
        model = platform.processor() or "unknown"
    if not vendor:
        vendor = "unknown"

    # psutil gives portable, reliable core counts and (sometimes) frequency.
    physical = psutil.cpu_count(logical=False)
    logical = psutil.cpu_count(logical=True)
    try:
        allowed = len(psutil.Process().cpu_affinity())
    except (AttributeError, OSError, psutil.Error):
        allowed = 0
    if allowed:
        logical = min(logical or allowed, allowed)
        physical = min(physical or allowed, allowed)
    if base is None or boost is None:
        try:
            freq = psutil.cpu_freq()
        except Exception:  # pragma: no cover - some platforms lack cpu_freq
            freq = None
        if freq is not None:
            if base is None and freq.min:
                base = float(freq.min)
            if boost is None and freq.max:
                boost = float(freq.max)

    return CPUInfo(
        vendor=_normalize_vendor(vendor),
        model=re.sub(r"\s+", " ", model).strip(),
        architecture=platform.machine() or "unknown",
        physical_cores=physical,
        logical_cores=logical,
        base_clock_mhz=round(base, 1) if base else None,
        boost_clock_mhz=round(boost, 1) if boost else None,
        isa_features=_detect_isa_features(),
    )


def _normalize_vendor(raw: str) -> str:
    r = raw.lower()
    if "amd" in r or "authenticamd" in r:
        return "AMD"
    if "intel" in r or "genuineintel" in r:
        return "Intel"
    if "arm" in r or r.startswith("0x41"):
        return "ARM"
    if "apple" in r:
        return "Apple"
    return raw or "unknown"
