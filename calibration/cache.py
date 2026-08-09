"""Calibration cache (Architecture §10: "cached in the local profile; subsequent
startups reuse the cache unless the profile changes materially").

The record is persisted to the local data directory (gitignored, never synced),
keyed by a **profile fingerprint** — a hash over the host's material hardware
identity. If the hardware changes in a way that matters (CPU, core count, RAM
size, ISA, GPU), the fingerprint changes and the stale cache is ignored, forcing
re-calibration. Transient facts (available RAM at read time) are deliberately
excluded from the fingerprint so ordinary load fluctuations don't invalidate it.

Nothing here ever touches the network (§10: "Calibration never transmits
anything").
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from profiler.models import CapabilityProfile

# Local, gitignored data home. Kept relative to the repo root for Phase 2; later
# phases centralize this in the Configuration Service.
from runtime import paths as _paths

from .models import SCHEMA_VERSION


def profile_fingerprint(profile: CapabilityProfile) -> str:
    """Stable hash of the host's material hardware identity."""
    cpu = profile.cpu
    igpu = profile.integrated_gpu
    material = {
        "schema": SCHEMA_VERSION,
        "arch": profile.platform.architecture,
        "cpu_vendor": cpu.vendor,
        "cpu_model": cpu.model,
        "physical_cores": cpu.physical_cores,
        "logical_cores": cpu.logical_cores,
        "isa_present": sorted(f.name for f in cpu.isa_features if f.present),
        # Round RAM to the nearest GiB so tiny reported-total differences between
        # boots don't churn the fingerprint.
        "ram_gib": round(profile.memory.total_bytes / (1024 ** 3)),
        "igpu": f"{igpu.vendor}/{igpu.model}" if igpu.present else "none",
    }
    blob = json.dumps(material, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def cache_path(fingerprint: str) -> Path:
    return _paths.calibration_dir() / f"{fingerprint}.json"


def load_cached(fingerprint: str) -> dict | None:
    """Return the cached record dict for this fingerprint, or None."""
    path = cache_path(fingerprint)
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    # Guard against a schema change or a fingerprint mismatch inside the file.
    if data.get("schema_version") != SCHEMA_VERSION:
        return None
    if data.get("profile_fingerprint") != fingerprint:
        return None
    return data


def save_record(record_dict: dict) -> Path:
    """Persist a record dict; returns the path written."""
    _paths.calibration_dir().mkdir(parents=True, exist_ok=True)
    fingerprint = record_dict["profile_fingerprint"]
    path = cache_path(fingerprint)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(record_dict, fh, indent=2)
    tmp.replace(path)  # atomic on POSIX
    return path
