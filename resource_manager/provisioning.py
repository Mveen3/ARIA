"""Provisioning Plan (Architecture §13) — pinned, persisted, versioned.

The Provisioning Plan fixes every decision that determines the meaning of
on-disk artifacts (embedding model, chunking, tokenizer, index schema). Its
defining invariant: **no Session Plan decision may alter it**, and changing a
pinned parameter requires an *explicit re-provision* that rebuilds affected
indices. This module enforces that operationally: once a plan exists on disk, a
mere config change does NOT silently overwrite it — you must re-provision.

The plan is persisted to a local, gitignored file, keyed by a content
``plan_version`` so an index can always be matched to the parameters that built
it (the basis of the Phase 5 Index Compatibility Guard, §24).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from runtime import paths as _paths

from .config import ResourceConfig
from .models import PLAN_SCHEMA_VERSION, ProvisioningPlan


def provisioning_path() -> Path:
    return _paths.plans_dir() / "provisioning_plan.json"


def _pinned_fields(config: ResourceConfig, capability_class: str) -> dict:
    """The decision set that defines on-disk artifacts. Its hash is the version.

    The reranker identity is pinned unconditionally. Whether reranking *runs* is
    a session decision that depends on the memory budget of the moment; whether a
    given cross-encoder is the one this index was built to be searched with is a
    property of the index, and must not change because the machine happened to be
    busy the day the plan was resolved.
    """
    return {
        "embedding_model_id": config.embedding_model_id,
        "embedding_model_version": config.embedding_model_version,
        "reranker_family": config.reranker_family,
        "tokenizer_id": config.tokenizer_id,
        "index_schema_version": config.index_schema_version,
        "chunk_prose_tokens": config.chunking.prose_chunk_tokens,
        "chunk_prose_overlap_tokens": config.chunking.prose_overlap_tokens,
        "chunk_code_strategy": config.chunking.code_strategy,
        "chunk_prose_strategy": config.chunking.prose_strategy,
    }


def _version_of(pinned: dict) -> str:
    blob = json.dumps(pinned, sort_keys=True).encode("utf-8")
    return "prov-" + hashlib.sha256(blob).hexdigest()[:12]


def _build(pinned: dict) -> ProvisioningPlan:
    return ProvisioningPlan(
        schema_version=PLAN_SCHEMA_VERSION,
        plan_version=_version_of(pinned),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        note="",
        **pinned,
    )


def _load() -> ProvisioningPlan | None:
    try:
        with provisioning_path().open(encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("schema_version") != PLAN_SCHEMA_VERSION:
        return None
    try:
        return ProvisioningPlan.from_dict(data)
    except TypeError:
        return None


def _save(plan: ProvisioningPlan) -> None:
    _paths.plans_dir().mkdir(parents=True, exist_ok=True)
    target = provisioning_path()
    tmp = target.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(plan.to_dict(), fh, indent=2)
    tmp.replace(target)


def resolve_provisioning_plan(
    config: ResourceConfig,
    capability_class: str,
    *,
    reprovision: bool = False,
    persist: bool = True,
) -> tuple[ProvisioningPlan, tuple[str, ...]]:
    """Return (plan, warnings).

    Behaviour that upholds the pinning invariant:
      * No plan on disk (or ``reprovision=True``) → build a fresh plan, persist it.
      * A plan exists and matches the current config → reuse it as-is.
      * A plan exists but the config's pinned params differ → **keep the existing
        pinned plan** and warn that a re-provision (index rebuild) is required to
        adopt the new parameters. The Session Plan can never force this change.
    """
    warnings: list[str] = []
    desired = _pinned_fields(config, capability_class)
    desired_version = _version_of(desired)

    existing = None if reprovision else _load()

    if existing is None:
        plan = _build(desired)
        if persist:
            _save(plan)
        return plan, tuple(warnings)

    if existing.plan_version == desired_version:
        return existing, tuple(warnings)

    warnings.append(
        f"Config pinned parameters differ from the persisted Provisioning Plan "
        f"({existing.plan_version}). Keeping the pinned plan; run an explicit "
        f"re-provision (reprovision=True) to adopt the new parameters — this "
        f"rebuilds affected indices (§13)."
    )
    return existing, tuple(warnings)
