"""Configuration Service — every policy number in one immutable object.

All memory policy is fractional: no absolute memory constant appears in core
logic; every memory value derives at runtime from a fraction times a detected
total. The same code therefore scales from an 8 GiB laptop to a 64 GiB
workstation without a special case.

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
    allowed_context_lengths: tuple[int, ...] = (4096, 8192, 16384, 32768)
    # The smallest window ARIA can actually work in. Its own prompt — tool
    # schemas for a dozen tools, host facts, retrieved excerpts, live system
    # state, conversation history — is well over a thousand tokens before the
    # user's question. Planning a 2048-token context produced a batch larger
    # than the KV cache on the first real turn: "failed to find a memory slot",
    # then a decode error, then a segfault. A window the assistant cannot fill
    # is not a smaller assistant, it is a broken one.
    min_working_context: int = 4096
    kv_margin: float = 0.10                    # KV budget headroom (§15)
    kv_element_bytes: int = 2                  # fp16 KV cache element (representative)
    thread_pct: float = 0.75                   # §15 thread allocation

    # --- Provisioning policy (pinned) — §13, §31 ----------------------------
    embedding_model_id: str = "bge-small-en-v1.5"
    embedding_model_version: str = "1.5"
    reranker_family: str = "bge-reranker-v2-m3"
    tokenizer_id: str = "bge-small-en-v1.5"
    chunking: ChunkingParams = field(default_factory=ChunkingParams)
    index_schema_version: str = "index.v1"

    # --- Reranker (§13) ------------------------------------------------------
    reranker_model_id: str = "bge-reranker-v2-m3"

    # --- Capability switches -------------------------------------------------
    # Whether a feature is *permitted* at all. Whether it is *worth it* on this
    # machine is decided by resource_manager.features from measured facts.
    allow_code_execution: bool = True
    allow_web_access: bool = True
    allow_file_writes: bool = True

    # --- Retrieval knobs -----------------------------------------------------
    retrieval_candidates: int = 40
    final_chunk_count: int = 6
    rrf_k: int = 60                            # Reciprocal Rank Fusion constant

    # --- Scope and safety ----------------------------------------------------
    # ARIA assists with the whole machine, so reads are broad by default and the
    # safety layer (orchestration.safety) — not a sandbox — is what stands
    # between a suggestion and a destructive change. Anything that modifies the
    # system outside the workspace requires the user's explicit approval.
    workspace_path: str = ""                   # scratch space; free to write
    indexed_folders: tuple[str, ...] = ()      # what setup chose to index
    read_roots: tuple[str, ...] = ()           # what may be read without asking
    require_approval_outside_workspace: bool = True

    def with_overrides(self, **kwargs) -> ResourceConfig:
        return replace(self, **kwargs)


def default_config() -> ResourceConfig:
    return ResourceConfig()
