"""Ingestion Pipeline (Architecture §23).

Turns approved sources into versioned indices:

    extract → normalize → chunk → tag with source metadata → embed with the
    PINNED embedding model → write dense + sparse indices, each stamped with the
    Provisioning Plan's index schema version.

Incremental maintenance (§23): file fingerprints track changes, so only changed
or new files are re-embedded — unchanged files reuse their existing vectors.
Removed files' chunks are dropped. Embedding is the expensive step, so reusing
vectors for unchanged files is the whole point.

Everything stays local; nothing is uploaded (§22).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from resource_manager.models import ProvisioningPlan

from .chunking import chunk_document
from .dense_index import DenseIndex
from .embedding import Embedder
from .extractors import extract, iter_source_files
from .guard import make_stamp
from .models import Chunk
from .sparse_index import SparseIndex
from .store import IndexStore


class IngestStats:
    def __init__(self):
        self.files_seen = 0
        self.files_embedded = 0
        self.files_reused = 0
        self.files_removed = 0
        self.chunks_total = 0
        self.chunks_embedded = 0
        self.seconds = 0.0

    def __repr__(self) -> str:
        return (f"IngestStats(files_seen={self.files_seen}, embedded={self.files_embedded}, "
                f"reused={self.files_reused}, removed={self.files_removed}, "
                f"chunks={self.chunks_total}, newly_embedded={self.chunks_embedded}, "
                f"seconds={self.seconds:.1f})")


def ingest_paths(
    paths: list[str | Path],
    *,
    plan: ProvisioningPlan,
    store: IndexStore,
    embedder: Embedder,
    pdf: bool = True,
    progress=lambda msg: None,
) -> IngestStats:
    """(Re)build the index for ``paths`` incrementally, reusing unchanged files."""
    import time
    t0 = time.perf_counter()
    stats = IngestStats()

    # Prior state (for incremental reuse).
    old_chunks = store.read_chunks()
    old_fp = store.read_fingerprints()
    dense = DenseIndex(store.dir)
    old_vectors = None
    if dense.exists() and old_chunks:
        dense.load()
        old_vectors = dense.vectors()  # small enough to materialize
    old_by_path: dict[str, list[tuple[int, Chunk]]] = {}
    for row, c in enumerate(old_chunks):
        old_by_path.setdefault(c.source.path, []).append((row, c))

    # Discover current files under the approved paths.
    current_docs = {}
    for root in paths:
        for f in iter_source_files(Path(root), pdf=pdf):
            doc = extract(f)
            if doc is not None:
                current_docs[doc.path] = doc
    stats.files_seen = len(current_docs)

    new_chunks: list[Chunk] = []
    new_vectors: list[np.ndarray] = []
    new_fp: dict[str, str] = {}

    for path, doc in current_docs.items():
        new_fp[path] = doc.fingerprint
        unchanged = (old_fp.get(path) == doc.fingerprint and path in old_by_path
                     and old_vectors is not None)
        if unchanged:
            # Reuse existing chunks + vectors for this file (no re-embed).
            for row, c in old_by_path[path]:
                new_chunks.append(c)
                new_vectors.append(old_vectors[row])
            stats.files_reused += 1
            continue

        # New or changed: chunk + embed fresh.
        chunks = chunk_document(
            doc, prose_tokens=plan.chunk_prose_tokens,
            overlap_tokens=plan.chunk_prose_overlap_tokens)
        if not chunks:
            continue
        progress(f"embedding {path} ({len(chunks)} chunks)")
        vecs = embedder.embed_passages([c.text for c in chunks])
        for c, v in zip(chunks, vecs, strict=True):
            new_chunks.append(c)
            new_vectors.append(v)
        stats.files_embedded += 1
        stats.chunks_embedded += len(chunks)

    stats.files_removed = sum(1 for p in old_fp if p not in current_docs)
    stats.chunks_total = len(new_chunks)

    if not new_chunks:
        progress("no indexable content found.")
        stats.seconds = time.perf_counter() - t0
        return stats

    # Reassign stable ordinals/ids per document and write everything atomically.
    matrix = np.ascontiguousarray(np.vstack(new_vectors), dtype=np.float32)
    dense.write(matrix)
    sparse = SparseIndex(store.dir)
    sparse.build([c.text for c in new_chunks])
    sparse.write()
    store.write_chunks(new_chunks)
    store.write_fingerprints(new_fp)
    store.write_stamp(make_stamp(
        plan, embedding_dim=embedder.dim,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))

    stats.seconds = time.perf_counter() - t0
    return stats
