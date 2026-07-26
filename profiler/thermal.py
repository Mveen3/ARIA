"""Thermal-sensor detection (Architecture §10, Thermal row).

The Profiler only reports *availability* of thermal/throttle sensors. Actually
reading temperatures under load — to reach thermal steady state — is the
Calibration Subsystem's job (§10, sustained-load probe, Phase 2). Knowing
whether sensors exist tells the later phases whether sustained-vs-peak behaviour
can be observed on this host at all.
"""

from __future__ import annotations

import glob
import platform

from .models import ThermalInfo
from .util import read_first_line


def detect_thermal() -> ThermalInfo:
    if platform.system() == "Linux":
        zones = sorted(glob.glob("/sys/class/thermal/thermal_zone*"))
        coolers = sorted(glob.glob("/sys/class/thermal/cooling_device*"))
        sources: list[str] = []
        for z in zones:
            t = read_first_line(f"{z}/type")
            if t:
                sources.append(t)
        return ThermalInfo(
            sensors_available=bool(zones),
            throttle_sensors_available=bool(coolers),
            sources=tuple(dict.fromkeys(sources)),  # de-dupe, keep order
            note="" if zones else "No thermal zones exposed by the OS.",
        )

    # Non-Linux best-effort via psutil.
    try:
        import psutil

        temps = psutil.sensors_temperatures()
        return ThermalInfo(
            sensors_available=bool(temps),
            throttle_sensors_available=False,
            sources=tuple(temps.keys()),
            note="Detected via psutil; throttle-sensor availability not enumerated.",
        )
    except Exception:
        return ThermalInfo(
            sensors_available=False,
            throttle_sensors_available=False,
            note="Thermal sensors not enumerable on this OS.",
        )
