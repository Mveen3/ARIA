"""Dense (vector) index (Architecture §23).

"Vector index over chunk embeddings, memory-mapped by default … Exact search for
small corpora … Similarity is cosine via inner product on normalized vectors."

Phase 5 ships the exact-search path: embeddings are stored as a single float32
matrix on disk and memory-mapped (``np.memmap``), so only the pages actually
touched are paged in by the OS — the spec's "only a small resident cache is
charged against B; the mapped bulk is elastic OS page cache" (§14). An
approximate (IVF-class) structure for large corpora is a later addition behind
this same interface (§23); exact search is correct and fast for personal-scale
corpora.

Deletions use tombstones (a boolean mask); compaction rewrites the matrix without
tombstoned rows (§23 tombstone-and-compact).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_VECTORS = "dense_vectors.f32.npy"
_MASK = "dense_live.npy"        # boolean: True = live, False = tombstoned


class DenseIndex:
    def __init__(self, directory: Path):
        self._dir = Path(directory)
        self._vectors: np.ndarray | None = None
        self._live: np.ndarray | None = None

    # ----------------------------------------------------------------- build
    def write(self, vectors: np.ndarray) -> None:
        """Persist the full embedding matrix (rows aligned with the chunk list)."""
        self._dir.mkdir(parents=True, exist_ok=True)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        np.save(self._dir / _VECTORS, vectors)
        np.save(self._dir / _MASK, np.ones(len(vectors), dtype=bool))
        self._vectors = None  # force a fresh memmap on next load

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        """Memory-map the vectors (mmap_mode='r') and load the live mask."""
        self._vectors = np.load(self._dir / _VECTORS, mmap_mode="r")
        self._live = np.load(self._dir / _MASK)

    @property
    def size(self) -> int:
        return 0 if self._vectors is None else int(self._vectors.shape[0])

    @property
    def dim(self) -> int:
        return 0 if self._vectors is None else int(self._vectors.shape[1])

    def vectors(self) -> np.ndarray:
        """Materialize the vector matrix in memory.

        The index is memory-mapped for search (§14); ingestion needs a real array
        to copy reused rows out of, so this is the one sanctioned place where the
        mapped bulk is read into RAM.
        """
        if self._vectors is None:
            self.load()
        return np.asarray(self._vectors)

    # ---------------------------------------------------------------- search
    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return the top-k (row_index, cosine_score), skipping tombstoned rows."""
        if self._vectors is None:
            self.load()
        q = np.asarray(query_vec, dtype=np.float32)
        scores = self._vectors @ q                    # cosine (rows are normalized)
        if self._live is not None:
            scores = np.where(self._live, scores, -np.inf)
        k = min(k, self.size)
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top if np.isfinite(scores[i])]

    # ------------------------------------------------------- tombstone/compact
    def tombstone(self, rows: set[int]) -> None:
        if self._live is None:
            self.load()
        for r in rows:
            if 0 <= r < len(self._live):
                self._live[r] = False
        np.save(self._dir / _MASK, self._live)

    def compact(self, keep_rows: list[int]) -> None:
        """Rewrite the matrix keeping only ``keep_rows`` (drops tombstoned rows)."""
        if self._vectors is None:
            self.load()
        kept = np.ascontiguousarray(self._vectors[keep_rows], dtype=np.float32)
        np.save(self._dir / _VECTORS, kept)
        np.save(self._dir / _MASK, np.ones(len(kept), dtype=bool))
        self._vectors = None
        self._live = None

    def exists(self) -> bool:
        return (self._dir / _VECTORS).exists()
