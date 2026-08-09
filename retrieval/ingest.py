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

from . import freshness
from .chunking import chunk_document
from .dense_index import DenseIndex
from .embedding import Embedder
from .extractors import (
    MAX_CHUNKS_PER_FILE,
    ExtractedDoc,
    extract,
    iter_source_files,
)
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
    exclude: tuple[str, ...] = (),
    progress=lambda msg: None,
) -> IngestStats:
    """(Re)build the index for ``paths`` incrementally, reusing unchanged files."""
    import time
    t0 = time.perf_counter()
    stats = IngestStats()

    # Prior state, in two tiers. The cheap tier — one fingerprint and one
    # `mtime:size` per file — is enough to decide whether anything needs doing.
    # The expensive tier (17 500 chunk records and the vector matrix, several
    # seconds to parse) is loaded only once that decision comes back "yes",
    # because the common case at startup is that nothing has changed and paying
    # seconds to confirm it would defeat the point of checking at all.
    old_fp = store.read_fingerprints()
    old_state = store.read_file_states()
    dense = DenseIndex(store.dir)
    reusable = dense.exists() and bool(old_fp)

    # Discover current files under the approved paths. Extraction happens during
    # the walk so a home directory is read once, not enumerated then re-read, and
    # progress is reported by count rather than per file — on 20 000 files a line
    # each is not progress, it is a wall of text.
    #
    # A file whose mtime and size match what was recorded cannot have new content
    # to embed, so it is never opened. That is what makes re-checking freshness at
    # every startup affordable: the walk stats 5 500 files in under a second,
    # where reading and hashing all of them takes several.
    #
    # `filestat.json` records every file *examined*, not every file indexed. The
    # difference matters: a few dozen files under a home directory are readable
    # but yield nothing (empty, or entirely filtered). Recording only the indexed
    # ones left those re-extracted on every pass, which kept the "nothing
    # changed" fast path below from ever firing — the walk was cheap and the
    # refresh still rebuilt the whole index every single startup.
    current_state: dict[str, str] = {}
    current_docs: dict[str, ExtractedDoc] = {}   # files that need (re-)embedding
    unchanged: list[str] = []                    # indexed, provably untouched
    scanned = 0
    for root in paths:
        for f in iter_source_files(Path(root), pdf=pdf, exclude=exclude):
            scanned += 1
            if scanned % 200 == 0:
                progress(f"scanning — {scanned} files, {len(current_docs)} changed")
            path = str(f)
            state = freshness.file_state(f)
            if reusable and state and old_state.get(path) == state:
                current_state[path] = state
                if path in old_fp:
                    unchanged.append(path)
                continue                 # not in old_fp → known to yield nothing
            doc = extract(f)
            if doc is None:
                # Unreadable or filtered. Still record it, so the next pass can
                # skip it without opening it again.
                if state:
                    current_state[path] = state
                continue
            current_state[doc.path] = state or freshness.file_state(doc.path)
            current_docs[doc.path] = doc

    stats.files_removed = sum(1 for p in old_fp if p not in current_state)

    # Nothing added, changed or removed: the index on disk is already correct.
    # Rewriting 17 500 chunks, a 27 MB vector matrix and the BM25 postings to
    # arrive at byte-identical files is pure cost, and it is the common case
    # every time ARIA starts.
    if reusable and not current_docs and not stats.files_removed:
        stats.files_reused = stats.files_seen = len(unchanged)
        stats.chunks_total = store.count_chunks()
        if current_state != old_state:
            store.write_file_states(current_state)
        stats.seconds = time.perf_counter() - t0
        return stats

    # There is real work to do, so the expensive prior state is worth loading,
    # and the embedding model is needed — both to embed the changed files and to
    # stamp the index with its dimension. Loading the model here rather than at
    # the top is what lets a caller hand over an unloaded embedder and pay
    # nothing when nothing has changed; `load()` is idempotent, so a caller that
    # already loaded one is unaffected.
    embedder.load()
    old_chunks = store.read_chunks()
    old_vectors = None
    if reusable and old_chunks:
        dense.load()
        old_vectors = dense.vectors()      # small enough to materialize
    old_by_path: dict[str, list[tuple[int, Chunk]]] = {}
    for row, c in enumerate(old_chunks):
        old_by_path.setdefault(c.source.path, []).append((row, c))

    new_chunks: list[Chunk] = []
    new_vectors: list[np.ndarray] = []
    new_fp: dict[str, str] = {}
    total_new = len(current_docs)

    for path in unchanged:
        rows = old_by_path.get(path)
        if not rows or old_vectors is None:
            # Recorded as indexed but carrying no chunks — an index written
            # before empty files were kept out of the fingerprint map. Drop the
            # record so the next pass re-examines the file.
            continue
        new_fp[path] = old_fp[path]
        for row, c in rows:
            new_chunks.append(c)
            new_vectors.append(old_vectors[row])
        stats.files_reused += 1

    for path, doc in current_docs.items():
        if (old_fp.get(path) == doc.fingerprint and path in old_by_path
                and old_vectors is not None):
            new_fp[path] = doc.fingerprint
            # Touched but not actually edited — reuse the vectors anyway.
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
            # No fingerprint recorded for a file that yielded nothing: the
            # fingerprint map is the record of what is *in* the index, and the
            # incremental fast path trusts it.
            continue
        new_fp[path] = doc.fingerprint
        # One enormous file must not dominate the index or the indexing time.
        # Its head is as retrievable as the whole of it, and a 5 000-chunk log
        # would otherwise cost more than every document the user wrote.
        if len(chunks) > MAX_CHUNKS_PER_FILE:
            chunks = chunks[:MAX_CHUNKS_PER_FILE]
        stats.files_embedded += 1
        if stats.files_embedded % 25 == 0 or stats.files_embedded == 1:
            progress(f"embedding — {stats.files_embedded}/{total_new} files, "
                     f"{stats.chunks_embedded} chunks")
        vecs = embedder.embed_passages([c.text for c in chunks])
        for c, v in zip(chunks, vecs, strict=True):
            new_chunks.append(c)
            new_vectors.append(v)
        stats.chunks_embedded += len(chunks)

    stats.chunks_total = len(new_chunks)
    stats.files_seen = len(new_fp)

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
    store.write_file_states(current_state)
    store.write_stamp(make_stamp(
        plan, embedding_dim=embedder.dim,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))

    stats.seconds = time.perf_counter() - t0
    return stats
