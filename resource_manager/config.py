"""Configuration Service (Architecture §31).

All policy is fractional- and policy-driven: "No absolute memory constant appears
in core logic; every memory value derives at runtime from a fraction times a
detected total" (§31). This module holds those fractions and gates as a single
immutable config object with the spec's default values, split to mirror the
two-phase plan (provisioning / session / privacy-security).

Override by constructing ``ResourceConfig`` with different values, or with
``dataclasses.replace(default_config(), reserve_pct=0.20)`` — the core logic
never hard-codes any of these numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

GB = 1000 ** 3          # reserve_floor is stated in GB in the spec
GIB = 1024 ** 3


@dataclass(frozen=True)
class BudgetSplit:
    """Fractions of the assistant budget B per component (§14, defaults sum 1.00)."""

    generation: float = 0.60          # model weights + runtime buffers (incl. iGPU offload)
    kv_cache: float = 0.22            # KV / context working set
    encoder: float = 0.10             # embedding + resident reranker
    retrieval_cache: float = 0.03     # hot vectors/postings (index bulk is mmap'd)
    orchestrator: float = 0.05        # orchestrator + sandbox working set

    def total(self) -> float:
        return (self.generation + self.kv_cache + self.encoder
                + self.retrieval_cache + self.orchestrator)


@dataclass(frozen=True)
class ChunkingParams:
    """Pinned chunking parameters (§13). Immutable for the life of an index."""

    prose_chunk_tokens: int = 512
    prose_overlap_tokens: int = 64
    code_strategy: str = "structure-aware (function/class units)"
    prose_strategy: str = "sentence-window with overlap"


@dataclass(frozen=True)
class ResourceConfig:
    # --- Session policy (floating) — §14, §15, §31 --------------------------
    reserve_floor_bytes: int = 4 * GB          # 4 GB (spec states GB, not GiB)
    reserve_pct: float = 0.25
    budget_split: BudgetSplit = field(default_factory=BudgetSplit)

    safety_factor: float = 1.25                # tier fit margin (§15)
    allowed_context_lengths: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768)
    kv_margin: float = 0.10                    # KV budget headroom (§15)
    kv_element_bytes: int = 2                  # fp16 KV cache element (representative)
    thread_pct: float = 0.75                   # §15 thread allocation

    # --- Provisioning policy (pinned) — §13, §31 ----------------------------
    embedding_model_id: str = "bge-small-en-v1.5"
    embedding_model_version: str = "1.5"
    reranker_family: str = "bge-reranker-base"
    tokenizer_id: str = "bge-small-en-v1.5"
    chunking: ChunkingParams = field(default_factory=ChunkingParams)
    index_schema_version: str = "index.v1"

    # --- Feature gates by class (§21, §24) ----------------------------------
    # A feature is allowed only if the finalized class is >= the named floor.
    reranking_min_class: str = "C1"
    # Speculative decoding is floored at C0 deliberately. §21 states its operative
    # criteria explicitly — "both models fit the generation budget" and
    # "Calibration shows a net token-rate gain" — and BOTH are checked directly
    # (memory fit in the tuner, gain by measurement). A higher class floor would
    # add a third, redundant gate that blocks a feature the machine has already
    # proven it benefits from, which contradicts the measured-not-assumed rule.
    speculative_decoding_min_class: str = "C0"
    adapters_min_class: str = "C2"
    hyde_min_class: str = "C2"
    multihop_min_class: str = "C3"
    code_execution_min_class: str = "C1"       # disabled below C1 by default (§5)

    # --- Retrieval knobs (§24, §31) -----------------------------------------
    retrieval_candidates: int = 40
    final_chunk_count: int = 6
    rrf_k: int = 60                            # Reciprocal Rank Fusion constant

    # --- Privacy / security (§31) -------------------------------------------
    airgap: bool = False
    workspace_path: str = ""                   # set by the user later (Phase 6 tools)
    indexed_folders: tuple[str, ...] = ()      # user-selected (Phase 5)
    sandbox_network: str = "deny"              # default-deny (§26)
    at_rest_encryption: bool = False
    exclude_from_backup: bool = True

    def with_overrides(self, **kwargs) -> "ResourceConfig":
        return replace(self, **kwargs)


def default_config() -> ResourceConfig:
    return ResourceConfig()
