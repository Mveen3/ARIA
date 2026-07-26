"""Platform detection (Architecture §10, Platform row).

Deliberately minimal and privacy-respecting: OS, OS release, CPU architecture,
and Python version. No hostname, username, serial numbers, or any identifier
that could fingerprint the user (§28, privacy model).
"""

from __future__ import annotations

import platform
import sys

from .models import PlatformInfo


def detect_platform() -> PlatformInfo:
    return PlatformInfo(
        os=platform.system() or "unknown",
        os_release=platform.release() or "unknown",
        architecture=platform.machine() or "unknown",
        python_version=sys.version.split()[0],
    )
