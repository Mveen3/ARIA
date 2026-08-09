"""Retrieval data model (Architecture §23–§24).

Plain, JSON-serializable data. A ``Chunk`` carries its text plus the source
metadata that makes every retrieved result attributable (path, location, section)
— the spec's output contract is "each chunk carrying text, source metadata, and
scores" (§24). The ``IndexStamp`` is what the Compatibility Guard checks.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceMetadata:
    """Where a chunk came from — enough to cite it precisely (§23)."""

    path: str
    kind: str                 # "prose" | "code"
    language: str = ""        # for code (python, javascript, …)
    start_line: int | None = None
    end_line: int | None = None
    section: str = ""         # markdown heading path / function-or-class name


@dataclass(frozen=True)
class Chunk:
    """One indexed unit of text with its provenance."""

    id: str                   # stable: f"{path}#{ordinal}"
    text: str
    source: SourceMetadata
    doc_fingerprint: str      # content hash of the source file (for incremental)
    ordinal: int              # position within the source document

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Chunk:
        return cls(
            id=d["id"], text=d["text"],
            source=SourceMetadata(**d["source"]),
            doc_fingerprint=d["doc_fingerprint"], ordinal=d["ordinal"],
        )


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk with retrieval scores and a per-stage provenance trail."""

    chunk: Chunk
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    # "" when the source file is unchanged since it was indexed, else
    # freshness.CHANGED or freshness.MISSING. Consumers must not present the
    # excerpt text of a stale chunk as the file's current contents.
    stale: str = ""


@dataclass(frozen=True)
class StageLatency:
    """Per-stage latency breakdown for the observability layer (§24 output contract)."""

    classify_ms: float = 0.0
    embed_query_ms: float = 0.0
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    fuse_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(frozen=True)
class RetrievalResult:
    """The retrieve() output contract (§24)."""

    query: str
    query_type: str           # "lexical" | "factoid" | "complex"
    strategy: str             # "sparse" | "dense+rerank" | "hybrid+rerank" | "hybrid"
    chunks: tuple[ScoredChunk, ...]
    latency: StageLatency
    reranked: bool
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "query_type": self.query_type,
            "strategy": self.strategy,
            "reranked": self.reranked,
            "latency": dataclasses.asdict(self.latency),
            "notes": list(self.notes),
            "chunks": [
                {
                    "id": sc.chunk.id,
                    "score": sc.score,
                    "path": sc.chunk.source.path,
                    "kind": sc.chunk.source.kind,
                    "section": sc.chunk.source.section,
                    "lines": [sc.chunk.source.start_line, sc.chunk.source.end_line],
                    "dense_rank": sc.dense_rank,
                    "sparse_rank": sc.sparse_rank,
                    "rerank_score": sc.rerank_score,
                    "stale": sc.stale,
                    "text": sc.chunk.text,
                }
                for sc in self.chunks
            ],
        }


@dataclass(frozen=True)
class IndexStamp:
    """Identity an index is built under — checked by the Compatibility Guard (§24).

    "query embeddings are only ever compared against an index built by the same
    embedding model and parameters" (§24). If any of these drift from the current
    Provisioning Plan, retrieval is blocked until a rebuild.
    """

    schema_version: str
    embedding_model_id: str
    embedding_model_version: str
    embedding_dim: int
    chunk_prose_tokens: int
    chunk_prose_overlap_tokens: int
    tokenizer_id: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> IndexStamp:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})
