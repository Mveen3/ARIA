"""Plan data models (Architecture §13, §17).

Two immutable plans, same structural-immutability discipline as earlier phases
(frozen dataclasses + tuples). Both are JSON-serializable: the Provisioning Plan
is persisted to disk with a version id; the Session Plan is the runtime contract
downstream components consume and never re-derive (§17 runtime-plan contract).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

PLAN_SCHEMA_VERSION = "plan.v1"


# --------------------------------------------------------------------------- #
# Provisioning Plan (pinned) — §13                                            #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ProvisioningPlan:
    """Pinned decisions that determine the meaning of on-disk artifacts (§13).

    Invariant: no Session Plan decision may alter any field here. Changing one
    requires an explicit re-provision (a new ``plan_version``) which rebuilds
    affected indices.
    """

    schema_version: str
    plan_version: str                 # unique id; bumping it means a re-provision
    created_at: str

    embedding_model_id: str
    embedding_model_version: str
    reranker_family: str | None
    tokenizer_id: str
    index_schema_version: str

    chunk_prose_tokens: int
    chunk_prose_overlap_tokens: int
    chunk_code_strategy: str
    chunk_prose_strategy: str

    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProvisioningPlan":
        return cls(**d)


# --------------------------------------------------------------------------- #
# Session Plan (floating) — §13, §15, §17                                     #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MemoryBudget:
    """Resolved absolute budgets (§14). Fractions are echoed for explainability."""

    ram_total_bytes: int
    ram_available_bytes: int
    reserve_bytes: int
    assistant_budget_bytes: int        # B
    generation_bytes: int
    kv_cache_bytes: int
    encoder_bytes: int
    retrieval_cache_bytes: int
    orchestrator_bytes: int
    fractions: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationChoice:
    tier: str
    params_b: float
    quantized_gib: float
    model_file: str                    # resolved by the Model Registry in Phase 4
    fits_generation_budget: bool
    est_decode_tok_s: float | None
    meets_decode_slo: bool
    note: str = ""


@dataclass(frozen=True)
class ContextChoice:
    context_length: int
    kv_footprint_bytes: int
    kv_budget_bytes: int
    est_prefill_tok_s: float | None
    est_ttft_s: float | None
    ttft_budget_s: float | None
    meets_ttft_slo: bool
    kv_metadata_estimated: bool        # True until Phase 4 provides real metadata
    note: str = ""


@dataclass(frozen=True)
class DeviceRouting:
    """Per-component compute-target routing (§15). Targets are 'measured-preferred'
    once accelerators are usable; today everything resolves to CPU (no backend)."""

    prefill_target: str
    decode_target: str
    embedding_target: str
    rerank_target: str
    index_search_target: str
    igpu_offload_layers: int
    note: str = ""


@dataclass(frozen=True)
class FeatureGates:
    """Enabled optional features for this session (§13, §21, §24)."""

    reranking: bool
    speculative_decoding: bool
    adapters: bool
    hyde: bool
    multi_hop: bool
    code_execution: bool


@dataclass(frozen=True)
class DegradationStep:
    rung: int                          # 1..8 per §16
    name: str
    reason: str


@dataclass(frozen=True)
class SessionPlan:
    schema_version: str
    generated_at: str
    provisioning_plan_version: str     # the pinned plan this session assumes
    capability_class: str              # finalized (Phase 2)

    budget: MemoryBudget
    generation: GenerationChoice
    context: ContextChoice
    thread_count: int
    routing: DeviceRouting
    features: FeatureGates

    degraded: bool
    degradation_trace: tuple[DegradationStep, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
