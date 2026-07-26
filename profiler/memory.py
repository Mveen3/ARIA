"""Memory detection (Architecture §10, Memory row).

Total RAM, available RAM at read time, page size, swap presence, and the
measured sustained bandwidth (delegated to the micro-probe). ``available_bytes``
is captured at read time because the Resource Manager (§14) uses it directly:
ARIA budgets against ``min(RAM_available, RAM_total - reserve)`` so it stays a
good citizen under real load.
"""

from __future__ import annotations

import os

import psutil

from .bandwidth import probe_bandwidth
from .models import MemoryInfo


def detect_memory(run_bandwidth_probe: bool = True) -> MemoryInfo:
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, AttributeError, OSError):
        page_size = 4096  # portable default; not a memory *budget* constant

    bandwidth = probe_bandwidth() if run_bandwidth_probe else _skipped_bandwidth()

    return MemoryInfo(
        total_bytes=vm.total,
        available_bytes=vm.available,
        page_size_bytes=page_size,
        swap_present=swap.total > 0,
        swap_total_bytes=swap.total,
        bandwidth=bandwidth,
    )


def _skipped_bandwidth():
    from .models import BandwidthMeasurement

    return BandwidthMeasurement(
        measured=False,
        gib_per_s=None,
        method="skipped",
        confidence="none",
        note="Bandwidth probe skipped by request.",
    )
