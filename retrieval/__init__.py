"""Knowledge & Retrieval Subsystem — indexing and searching the user's files.

Turns the user's own documents and code into a searchable local knowledge base
and, per query, returns a small set of highly relevant, source-tagged chunks. All
indices and content stay on disk and in local memory; nothing is uploaded.

In order:
  * Ingestion with the PINNED embedding model and schema stamping,
  * dense (vector) then sparse (BM25) indices,
  * fusion (Reciprocal Rank Fusion) then the (class-gated) reranker,
  * the Index Compatibility Guard,
  * tombstone-and-compact incremental maintenance.

Public entry points:

    from retrieval import ingest_paths, Retriever
"""

from .ingest import ingest_paths
from .retriever import Retriever

__all__ = ["Retriever", "ingest_paths"]
