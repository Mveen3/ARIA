"""Inference data model (Architecture §18–§19).

Plain, immutable-ish data passed across the Gateway boundary: real model
metadata (read from the GGUF, replacing Phase 3's representative estimates),
streamed generation chunks with boundary signals, and per-turn stats used by the
real-backend re-calibration.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from enum import Enum
from typing import Any


@dataclass(frozen=True)
class ModelMetadata:
    """Real model metadata read from the GGUF header (§19 model_metadata()).

    These are the *actual* values (layers, KV heads, head dim, context ceiling,
    tokenizer identity) that Phase 3 could only estimate from a representative
    architecture. Feeding them back makes KV-cache budgeting exact.
    """

    name: str
    architecture: str
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    embedding_length: int
    context_ceiling: int
    vocab_size: int
    tokenizer_model: str
    bos_token_id: int | None
    eos_token_id: int | None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class BoundaryType(str, Enum):
    """Structured stream boundaries (§18) the Orchestrator (Phase 6) dispatches on."""

    TOKEN = "token"                 # an ordinary generated token
    FINAL_ANSWER = "final_answer"   # generation reached a stop / EOS: turn complete
    TOOL_CALL = "tool_call"         # model emitted a tool-call boundary marker
    CANCELLED = "cancelled"         # cancel() was requested mid-stream
    ERROR = "error"


@dataclass(frozen=True)
class GenerationChunk:
    """One item in the token stream: a token or a boundary signal (§18)."""

    type: BoundaryType
    text: str = ""
    token_id: int | None = None
    payload: str = ""               # e.g. accumulated tool-call text at a TOOL_CALL boundary


@dataclass(frozen=True)
class GenerationStats:
    """Per-turn measured performance — the raw material for real re-calibration."""

    prompt_tokens: int
    generated_tokens: int
    prefill_seconds: float
    decode_seconds: float
    prefill_tok_s: float | None
    decode_tok_s: float | None
    prefix_cache_hit: bool
    context_length: int
    threads: int

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class PrefixHandle:
    """A reference to a cached (or freshly built) stable-prefix KV state (§18)."""

    key: str                        # content hash of the prefix text
    n_tokens: int
    cache_hit: bool
