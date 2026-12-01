"""Ingestion Pipeline.

Turns approved sources into versioned indices:

    extract → normalize → chunk → tag with source metadata → embed with the
    PINNED embedding model → write dense + sparse indices, each stamped with the
    Provisioning Plan's index schema version.

Incremental maintenance: file fingerprints track changes, so only changed
or new files are re-embedded — unchanged files reuse their existing vectors.
Removed files' chunks are dropped. Embedding is the expensive step, so reusing
vectors for unchanged files is the whole point.

Everything stays local; nothing is uploaded.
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
    stamp = store.read_stamp()
    old_fp = store.read_fingerprints()
    old_state = store.read_file_states()
    dense = DenseIndex(store.dir)
    from .guard import IndexIncompatibleError, check
    reusable = dense.exists() and stamp is not None
    if reusable:
        try:
            check(stamp, plan)
        except IndexIncompatibleError:
            reusable = False

    # Keep only paths during discovery. Read each changed document when it is
    # ready to embed, so peak memory does not include the full source corpus.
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
    changed_paths: list[str] = []
    unchanged: list[str] = []                    # indexed, provably untouched
    scanned = 0
    for root in paths:
        for f in iter_source_files(Path(root), pdf=pdf, exclude=exclude):
            scanned += 1
            if scanned % 200 == 0:
                progress(f"scanning — {scanned} files, {len(changed_paths)} changed")
            path = str(f)
            if path in current_state:
                continue
            state = freshness.file_state(f)
            current_state[path] = state
            if reusable and state and old_state.get(path) == state:
                if path in old_fp:
                    unchanged.append(path)
                continue                 # not in old_fp → known to yield nothing
            changed_paths.append(path)

    stats.files_removed = sum(1 for p in old_fp if p not in current_state)

    # Nothing added, changed or removed: the index on disk is already correct.
    # Rewriting 17 500 chunks, a 27 MB vector matrix and the BM25 postings to
    # arrive at byte-identical files is pure cost, and it is the common case
    # every time ARIA starts.
    if reusable and not changed_paths and not stats.files_removed:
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
    dimension = embedder.load() if changed_paths or not reusable else stamp.embedding_dim
    may_reuse_chunks = unchanged or any(path in old_fp for path in changed_paths)
    old_chunks = store.read_chunks() if reusable and may_reuse_chunks else []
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
    total_new = len(changed_paths)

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

    for path in changed_paths:
        doc = extract(Path(path))
        if doc is None:
            continue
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

    # Reassign stable ordinals/ids per document and write everything atomically.
    matrix = (np.ascontiguousarray(np.vstack(new_vectors), dtype=np.float32) if new_vectors
              else np.empty((0, dimension), dtype=np.float32))
    dense.write(matrix)
    sparse = SparseIndex(store.dir)
    sparse.build([c.text for c in new_chunks])
    sparse.write()
    store.write_chunks(new_chunks)
    store.write_fingerprints(new_fp)
    store.write_file_states(current_state)
    store.write_stamp(make_stamp(
        plan, embedding_dim=dimension,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))

    stats.seconds = time.perf_counter() - t0
    return stats
