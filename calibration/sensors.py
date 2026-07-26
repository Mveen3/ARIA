"""Lightweight thermal / frequency sampling for the sustained-load probe.

Phase 1's Profiler reports whether thermal sensors *exist*; Phase 2 actually
*reads* them, but only while a load is running, to observe throttling. Reads are
best-effort and return None when unavailable so the probe still works on hosts
without exposed sensors (it just can't attribute a slowdown to temperature).
"""

from __future__ import annotations

import glob

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None  # type: ignore

_THERMAL_TEMP_GLOB = "/sys/class/thermal/thermal_zone*/temp"


def read_max_temp_c() -> float | None:
    """Hottest thermal-zone reading in °C (Linux sysfs), or None."""
    hottest: float | None = None
    for path in glob.glob(_THERMAL_TEMP_GLOB):
        try:
            with open(path, encoding="utf-8") as fh:
                milli = int(fh.read().strip())
        except (OSError, ValueError):
            continue
        # sysfs reports millidegrees Celsius.
        c = milli / 1000.0
        # Ignore obviously bogus zones (some report 0 or huge sentinels).
        if 0 < c < 150 and (hottest is None or c > hottest):
            hottest = c
    if hottest is not None:
        return hottest
    # Fallback: psutil sensors (non-Linux or when sysfs is absent).
    if psutil is not None and hasattr(psutil, "sensors_temperatures"):
        try:
            temps = psutil.sensors_temperatures()
        except Exception:
            temps = {}
        cur = [s.current for group in temps.values() for s in group if s.current]
        if cur:
            return max(cur)
    return None


def read_cpu_freq_mhz() -> float | None:
    """Current CPU frequency in MHz, or None."""
    if psutil is None:
        return None
    try:
        freq = psutil.cpu_freq()
    except Exception:
        return None
    return float(freq.current) if freq and freq.current else None
