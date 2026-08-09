"""Setup state — what Phase 1 decided, so Phase 2 never has to decide it again.

Setup profiles the machine, measures it, picks a compute device and a model,
indexes files and benchmarks the optional features. All of that is expensive and
none of it changes between runs, so it is written here once and read back at
startup. ``aria run`` refuses to guess: if this file is missing or was written
for different hardware, it says so and points at ``aria setup``.

The hardware fingerprint is the guard. Swap the RAM or plug in an eGPU and the
fingerprint changes, which is exactly when the recorded decisions stop being
true.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import paths

SCHEMA_VERSION = "setup.v2"


@dataclass
class DeviceChoice:
    """The compute target generation runs on, chosen by measurement in setup."""

    backend: str = "cpu"              # "vulkan" | "cuda" | "metal" | "cpu"
    kind: str = "cpu"                 # "discrete" | "integrated" | "cpu"
    name: str = "CPU"
    device_index: int | None = None   # index within the backend's device list
    visible_env: dict[str, str] = field(default_factory=dict)
    vram_total_bytes: int = 0
    vram_free_bytes: int = 0
    gpu_layers: int = 0               # layers to offload (0 = pure CPU)
    kv_budget_bytes: int = 0          # VRAM left for the KV cache after weights
    encoders_on_device: bool = False  # embedder/reranker share the GPU
    measured_decode_tok_s: float | None = None
    measured_prefill_tok_s: float | None = None
    note: str = ""


@dataclass
class IndexChoice:
    name: str = "machine"
    roots: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    files: int = 0
    chunks: int = 0
    indexed_at: str = ""


@dataclass
class SetupState:
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""
    host_fingerprint: str = ""
    complete: bool = False
    stages_done: tuple[str, ...] = ()

    capability_class: str = ""
    model_tier: str = ""
    context_length: int = 0
    threads: int = 0

    device: DeviceChoice = field(default_factory=DeviceChoice)
    index: IndexChoice = field(default_factory=IndexChoice)
    features: dict[str, bool] = field(default_factory=dict)
    feature_reasons: dict[str, str] = field(default_factory=dict)
    answers: dict[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    # ------------------------------------------------------------- lifecycle
    def touch(self) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not self.created_at:
            self.created_at = now
        self.updated_at = now

    def mark_stage(self, name: str) -> None:
        if name not in self.stages_done:
            self.stages_done = (*self.stages_done, name)

    def matches_host(self, fingerprint: str) -> bool:
        return bool(self.host_fingerprint) and self.host_fingerprint == fingerprint

    # ----------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SetupState:
        data = dict(raw)
        device = DeviceChoice(**data.pop("device", {}) or {})
        index_raw = data.pop("index", {}) or {}
        index_raw["roots"] = tuple(index_raw.get("roots") or ())
        index_raw["excluded"] = tuple(index_raw.get("excluded") or ())
        index = IndexChoice(**index_raw)
        data["stages_done"] = tuple(data.get("stages_done") or ())
        data["notes"] = tuple(data.get("notes") or ())
        known = {f.name for f in dataclasses.fields(cls)}
        data = {k: v for k, v in data.items() if k in known}
        return cls(device=device, index=index, **data)


def state_path() -> Path:
    return paths.sub("setup.json")


def load_state() -> SetupState | None:
    """The recorded setup, or None if absent/unreadable/written by an old build."""
    path = state_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if raw.get("schema_version") != SCHEMA_VERSION:
        return None
    try:
        return SetupState.from_dict(raw)
    except (TypeError, ValueError):
        return None


def save_state(state: SetupState) -> Path:
    """Persist atomically: a half-written setup.json would look like a bad setup."""
    state.touch()
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")
    tmp.replace(path)
    return path
