"""Knowledge & Retrieval Subsystem (Architecture §22–§24, Build Order Phase 5).

Turns the user's own documents and code into a searchable local knowledge base
and, per query, returns a small set of highly relevant, source-tagged chunks. All
indices and content stay on disk and in local memory; nothing is uploaded.

Phase 5 delivers, in the spec's order (§32):
  * Ingestion with the PINNED embedding model and schema stamping (§23),
  * dense (vector) then sparse (BM25) indices,
  * fusion (Reciprocal Rank Fusion) then the (class-gated) reranker (§24),
  * the Index Compatibility Guard (§24),
  * tombstone-and-compact incremental maintenance (§23).

Public entry points:

    from retrieval import ingest_paths, Retriever
"""

from .ingest import ingest_paths
from .retriever import Retriever

__all__ = ["ingest_paths", "Retriever"]
