"""Disk detection (Architecture §10, Disk row).

Reports free space on the volume that will hold models and indices, the storage
class (SSD vs HDD), and memory-map viability. ``mmap_viable`` matters because the
retrieval design memory-maps index bulk by default (§14, §23) — the Resource
Manager charges only a small resident cache against RAM and lets the OS page
cache manage the rest. That elasticity assumes a real disk-backed, mmap-friendly
filesystem, which is what this flag verifies.
"""

from __future__ import annotations

import os
import platform
import re

import psutil

from .models import DiskInfo
from .util import read_int

# Filesystems that are RAM-backed or otherwise unsuitable as the model/index home.
_MEMORY_BACKED_FS = {"tmpfs", "ramfs", "devtmpfs"}


def _device_for_path(path: str) -> tuple[str, str]:
    """Return (device, fstype) for the mount backing `path`, best-effort."""
    best_mount = ""
    best_dev = ""
    best_fs = ""
    try:
        parts = psutil.disk_partitions(all=True)
    except Exception:
        return "", ""
    real = os.path.realpath(path)
    for p in parts:
        if real.startswith(p.mountpoint) and len(p.mountpoint) >= len(best_mount):
            best_mount = p.mountpoint
            best_dev = p.device
            best_fs = p.fstype
    return best_dev, best_fs


def _base_block_name(device: str) -> str:
    """Map a partition device to its base disk under /sys/block.

    e.g. /dev/nvme0n1p2 -> nvme0n1 ; /dev/sda3 -> sda.
    """
    name = os.path.basename(device)
    if name.startswith("nvme"):
        return re.sub(r"p\d+$", "", name)
    return re.sub(r"\d+$", "", name)


def _storage_class(device: str, fstype: str) -> str:
    if platform.system() != "Linux" or not device.startswith("/dev/"):
        return "unknown"
    base = _base_block_name(device)
    if base.startswith("nvme"):
        return "ssd"  # NVMe is always solid-state
    rota = read_int(f"/sys/block/{base}/queue/rotational")
    if rota == 0:
        return "ssd"
    if rota == 1:
        return "hdd"
    return "unknown"


def detect_disk(path: str | None = None) -> DiskInfo:
    target = path or os.getcwd()
    try:
        usage = psutil.disk_usage(target)
        free = usage.free
    except Exception:
        free = 0

    device, fstype = _device_for_path(target)
    storage = _storage_class(device, fstype)

    mmap_viable = True
    note = ""
    if fstype in _MEMORY_BACKED_FS:
        mmap_viable = False
        note = f"Path is on a memory-backed filesystem ({fstype}); not a durable model/index home."
    elif storage == "hdd":
        note = "Rotational disk: memory-mapped random reads will be slow; SSD recommended."
    elif storage == "unknown":
        note = "Storage class could not be determined; assuming mmap-viable."

    return DiskInfo(
        path=target,
        free_bytes=free,
        storage_class=storage,
        mmap_viable=mmap_viable,
        note=note,
    )
