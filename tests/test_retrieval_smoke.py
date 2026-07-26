"""Phase 5 smoke tests — Knowledge & Retrieval contracts & invariants.

Model-independent by design: they exercise tokenization, chunking, the sparse
(BM25) index, RRF fusion, query classification, and — the key correctness
invariant — the Index Compatibility Guard (§24), all without the embedding model.
A tiny end-to-end ingest+search over synthetic docs uses a fake embedder so it
runs on CI without the GGUF.

Run:  python -m pytest tests/ -q
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from retrieval import guard, query_pipeline
from retrieval.chunking import chunk_document
from retrieval.extractors import ExtractedDoc
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.models import IndexStamp
from retrieval.sparse_index import SparseIndex
from retrieval.tokenization import tokenize


# ------------------------------------------------------------- tokenization
def test_tokenizer_preserves_identifiers_and_parts():
    toks = tokenize("call get_user_id() and std::vector<int>")
    assert "get_user_id" in toks            # whole identifier preserved
    assert "user" in toks and "id" in toks  # …and its parts, for partial matches
    assert "std" in toks and "vector" in toks


# --------------------------------------------------------------- chunking
def test_python_code_chunks_by_function():
    src = "import os\n\n\ndef alpha():\n    return 1\n\n\nclass Beta:\n    def m(self):\n        return 2\n"
    doc = ExtractedDoc(path="x.py", kind="code", language="python", text=src, fingerprint="fp")
    chunks = chunk_document(doc, prose_tokens=512, overlap_tokens=64)
    sections = {c.source.section for c in chunks}
    assert "def alpha" in sections and "class Beta" in sections
    for c in chunks:
        assert c.source.start_line and c.source.end_line   # line ranges tagged


def test_prose_chunks_track_markdown_sections():
    md = "# Title\n\n## Setup\n\nInstall the thing. Run it now.\n\n## Usage\n\nDo the task well.\n"
    doc = ExtractedDoc(path="d.md", kind="prose", language="md", text=md, fingerprint="fp")
    chunks = chunk_document(doc, prose_tokens=8, overlap_tokens=2)
    sections = {c.source.section for c in chunks}
    assert any("Setup" in s for s in sections) or any("Usage" in s for s in sections)


# ----------------------------------------------------------------- sparse
def test_bm25_ranks_exact_symbol_first(tmp_path):
    idx = SparseIndex(tmp_path)
    idx.build([
        "the memory watchdog trims context under pressure",
        "reciprocal rank fusion merges ranked lists",
        "the model registry verifies a sha256 hash",
    ])
    hits = idx.search("reciprocal rank fusion", k=3)
    assert hits and hits[0][0] == 1          # doc 1 is the exact match


def test_bm25_tombstone_excludes_doc(tmp_path):
    idx = SparseIndex(tmp_path)
    idx.build(["alpha beta gamma", "alpha delta"])
    idx.tombstone({0})
    hits = dict(idx.search("alpha", k=5))
    assert 0 not in hits and 1 in hits


# ------------------------------------------------------------------ fusion
def test_rrf_rewards_agreement():
    # Doc 2 appears high in both lists → should win.
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 3, 1]], k=60)
    assert fused[0][0] == 2


# ------------------------------------------------------- query classification
@pytest.mark.parametrize("q,expected", [
    ("get_user_id", "lexical"),
    ("MemoryWatchdog", "lexical"),
    ("compare the provisioning plan and the session plan trade-offs", "complex"),
    ("what is a capability profile", "factoid"),
])
def test_query_classification(q, expected):
    assert query_pipeline.classify(q) == expected


# --------------------------------------------------- compatibility guard (§24)
def _stamp(**over):
    base = dict(schema_version="index.v1", embedding_model_id="bge-small-en-v1.5",
                embedding_model_version="1.5", embedding_dim=384,
                chunk_prose_tokens=512, chunk_prose_overlap_tokens=64,
                tokenizer_id="bge-small-en-v1.5", created_at="t")
    base.update(over)
    return IndexStamp(**base)


class _Plan:
    index_schema_version = "index.v1"
    embedding_model_id = "bge-small-en-v1.5"
    embedding_model_version = "1.5"
    chunk_prose_tokens = 512
    chunk_prose_overlap_tokens = 64
    tokenizer_id = "bge-small-en-v1.5"


def test_guard_passes_on_match():
    guard.check(_stamp(), _Plan())            # no raise


def test_guard_blocks_on_embedding_mismatch():
    with pytest.raises(guard.IndexIncompatibleError):
        guard.check(_stamp(embedding_model_id="other-model"), _Plan())


def test_guard_blocks_on_schema_mismatch():
    with pytest.raises(guard.IndexIncompatibleError):
        guard.check(_stamp(schema_version="index.v2"), _Plan())


# --------------------------------------------- end-to-end with a fake embedder
class _FakeEmbedder:
    """Deterministic hashing embedder — no model needed, but exercises the full
    ingest→dense→search path and the guard."""

    dim = 16
    model_id = "bge-small-en-v1.5"

    def load(self):
        return self.dim

    def _vec(self, text: str):
        rng = np.random.default_rng(abs(hash(text.lower())) % (2**32))
        v = rng.standard_normal(self.dim).astype(np.float32)
        return v / (np.linalg.norm(v) or 1.0)

    def embed_passages(self, texts):
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


def test_end_to_end_ingest_and_search(tmp_path, monkeypatch):
    from retrieval.ingest import ingest_paths
    from retrieval.retriever import Retriever
    from retrieval.store import IndexStore

    # Corpus and index live in SEPARATE directories (as in real use, where the
    # index is under data/, outside the indexed paths).
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text("# Cats\n\nCats purr and nap in the sun.\n")
    (corpus / "b.md").write_text("# Rockets\n\nRockets burn fuel to reach orbit.\n")

    store = IndexStore("unit")
    monkeypatch.setattr(store, "dir", tmp_path / "index")

    plan = _Plan()
    emb = _FakeEmbedder()
    stats = ingest_paths([corpus], plan=plan, store=store, embedder=emb, pdf=False)
    assert stats.chunks_total >= 2 and stats.files_embedded == 2

    r = Retriever(store, plan, embedder=emb, rerank_enabled=False, final_k=2)
    result = r.retrieve("rockets and orbit")
    assert result.chunks
    assert any("Rockets" in sc.chunk.text or "orbit" in sc.chunk.text for sc in result.chunks)

    # Incremental: re-ingest reuses (no re-embed).
    stats2 = ingest_paths([corpus], plan=plan, store=store, embedder=emb, pdf=False)
    assert stats2.files_reused == 2 and stats2.files_embedded == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
