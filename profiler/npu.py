"""NPU detection.

NPUs are the hardest accelerator to detect honestly: presence of silicon does not
imply a usable path. So this reports present/absent, vendor family and driver
version, and — decisively — *whether an installed execution provider can actually
target it*. If nothing can target it, it is present-but-unusable and excluded
from the compute-target list.
"""

from __future__ import annotations

import glob
import platform

from .models import NPUInfo
from .util import read_first_line, read_text

_DRIVER_VENDOR = {
    "intel_vpu": "Intel VPU",
    "amdxdna": "AMD XDNA (Ryzen AI)",
    "qaic": "Qualcomm AIC",
}


def _driver_of(accel_sysfs: str) -> str:
    uevent = read_text(f"{accel_sysfs}/device/uevent") or ""
    for line in uevent.splitlines():
        if line.startswith("DRIVER="):
            return line.split("=", 1)[1].strip()
    return ""


def detect_npu() -> NPUInfo:
    if platform.system() != "Linux":
        return NPUInfo(
            present=False,
            note="NPU enumeration not implemented on this OS; reported absent conservatively.",
        )

    accel_nodes = sorted(glob.glob("/sys/class/accel/accel*"))
    dev_nodes = sorted(glob.glob("/dev/accel/accel*"))
    if not accel_nodes and not dev_nodes:
        return NPUInfo(
            present=False,
            note="No kernel accel device present; no user-space NPU path on this host.",
        )

    driver = _driver_of(accel_nodes[0]) if accel_nodes else ""
    vendor_family = _DRIVER_VENDOR.get(driver, driver or "unknown")
    driver_version = ""
    if accel_nodes:
        driver_version = read_first_line(f"{accel_nodes[0]}/device/driver/module/version") or ""

    return NPUInfo(
        present=True,
        vendor_family=vendor_family,
        driver_version=driver_version,
        # Whether an EP can target it is decided by the orchestrator from the
        # backend inventory (OpenVINO NPU plugin / ORT NPU EP). Default False.
        execution_provider_can_target=False,
        usable=False,
        note="Accel device present; usability depends on an installed NPU execution provider.",
    )
