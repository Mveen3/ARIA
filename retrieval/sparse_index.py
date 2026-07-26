"""Sparse (BM25) index (Architecture §23).

"BM25 over tokenized chunks, with tokenization that preserves technical terms,
identifiers, hyphenated tokens, and code symbols intact." A hand-rolled BM25
(Okapi) over the code-aware tokenizer keeps this dependency-free and gives us the
tokenization control the spec asks for. Deletions use the same tombstone strategy
as the dense index (§23).

The postings and document stats are persisted as JSON; the index is small
relative to the vectors and loads fully into memory.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .tokenization import tokenize

_FILE = "sparse_bm25.json"
_K1 = 1.5
_B = 0.75


class SparseIndex:
    def __init__(self, directory: Path):
        self._dir = Path(directory)
        self._postings: dict[str, list[tuple[int, int]]] = {}   # term -> [(doc, tf)]
        self._doc_len: list[int] = []
        self._live: list[bool] = []
        self._avg_len: float = 0.0
        self._n: int = 0

    # ----------------------------------------------------------------- build
    def build(self, chunk_texts: list[str]) -> None:
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        doc_len: list[int] = []
        for doc_id, text in enumerate(chunk_texts):
            toks = tokenize(text)
            doc_len.append(len(toks))
            for term, tf in Counter(toks).items():
                postings[term].append((doc_id, tf))
        self._postings = dict(postings)
        self._doc_len = doc_len
        self._live = [True] * len(doc_len)
        self._n = len(doc_len)
        self._avg_len = (sum(doc_len) / self._n) if self._n else 0.0

    def write(self) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "postings": {t: pl for t, pl in self._postings.items()},
            "doc_len": self._doc_len,
            "live": self._live,
            "avg_len": self._avg_len,
            "n": self._n,
        }
        tmp = self._dir / (_FILE + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(self._dir / _FILE)

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        data = json.loads((self._dir / _FILE).read_text(encoding="utf-8"))
        self._postings = {t: [tuple(x) for x in pl] for t, pl in data["postings"].items()}
        self._doc_len = data["doc_len"]
        self._live = data["live"]
        self._avg_len = data["avg_len"]
        self._n = data["n"]

    def exists(self) -> bool:
        return (self._dir / _FILE).exists()

    # ---------------------------------------------------------------- search
    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Top-k (doc_id, bm25_score) for the query, skipping tombstoned docs."""
        if not self._n:
            return []
        q_terms = set(tokenize(query))
        scores: dict[int, float] = defaultdict(float)
        for term in q_terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (self._n - df + 0.5) / (df + 0.5))
            for doc_id, tf in postings:
                if not self._live[doc_id]:
                    continue
                dl = self._doc_len[doc_id] or 1
                denom = tf + _K1 * (1 - _B + _B * dl / (self._avg_len or 1))
                scores[doc_id] += idf * (tf * (_K1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
        return [(doc_id, float(s)) for doc_id, s in ranked]

    # ------------------------------------------------------- tombstone/compact
    def tombstone(self, rows: set[int]) -> None:
        for r in rows:
            if 0 <= r < len(self._live):
                self._live[r] = False
        self.write()
