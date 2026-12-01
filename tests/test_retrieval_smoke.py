"""Retrieval smoke tests — indexing and search contracts and invariants.

Model-independent by design: they exercise tokenization, chunking, the sparse
(BM25) index, RRF fusion, query classification, and — the key correctness
invariant — the Index Compatibility Guard, all without the embedding model.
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


# --------------------------------------------------- compatibility guard
def test_browser_and_editor_state_is_never_indexed(tmp_path, monkeypatch):
    """Regression: entries like ".config/google-chrome" sat in SKIP_DIRS, which
    is matched one directory name at a time, so they never fired. 758 chunks of
    Chrome profile data — extension manifests, a password-strength wordlist —
    were indexed and came back as "sources" for questions about the user's own
    files."""
    from retrieval import extractors
    from retrieval.extractors import iter_source_files

    # pytest's tmp_path lives under /tmp, which is (correctly) never indexed.
    monkeypatch.setattr(extractors, "SKIP_PREFIXES", ("/proc", "/sys", "/dev"))
    home = tmp_path / "home"
    noise = [
        home / ".config/google-chrome/Default/Extensions/abc/manifest.json",
        home / ".config/google-chrome/ZxcvbnData/3/english_wikipedia.txt",
        home / ".mozilla/firefox/profile/prefs.js",
        home / ".local/share/Trash/files/deleted.md",
        home / ".vscode/extensions/some.ext/bundle.js",
        home / "project/node_modules/left-pad/index.js",
    ]
    keep = [home / "Documents/notes.md", home / ".bashrc",
            home / "project/src/main.py", home / "project/extensions/mine.py"]
    for path in noise + keep:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("content here\nmore content\n")

    found = {str(p) for p in iter_source_files(home)}
    for path in noise:
        assert str(path) not in found, f"should not index {path}"
    for path in keep:
        assert str(path) in found, f"should index {path}"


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


# --------------------------------------------------------------------------- #
# Freshness: the index is a snapshot, and the machine keeps moving.           #
# --------------------------------------------------------------------------- #
def _corpus_and_store(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "notes.md").write_text("# Notes\n\nThe deploy key lives in vault A.\n")
    store = IndexStoreFor(tmp_path, monkeypatch)
    return corpus, store


def IndexStoreFor(tmp_path, monkeypatch):
    from retrieval.store import IndexStore

    store = IndexStore("unit")
    monkeypatch.setattr(store, "dir", tmp_path / "index")
    return store


def test_unchanged_rescan_skips_reading_files_entirely(tmp_path, monkeypatch):
    """The startup refresh must not open files whose stat is unchanged.

    This is the whole reason refreshing on every run is affordable: on a home
    directory it is the difference between a sub-second walk and a multi-second
    read of every indexed file.
    """
    from retrieval import ingest as ingest_mod
    from retrieval.ingest import ingest_paths

    corpus, store = _corpus_and_store(tmp_path, monkeypatch)
    plan, emb = _Plan(), _FakeEmbedder()
    ingest_paths([corpus], plan=plan, store=store, embedder=emb, pdf=False)

    opened = []
    real_extract = ingest_mod.extract
    monkeypatch.setattr(ingest_mod, "extract",
                        lambda p: (opened.append(str(p)), real_extract(p))[1])

    stats = ingest_paths([corpus], plan=plan, store=store, embedder=emb, pdf=False)
    assert opened == [], "an unchanged file was read during the refresh"
    assert stats.files_reused == 1 and stats.files_embedded == 0
    assert stats.chunks_total > 0, "reported an empty index on a no-op refresh"


def test_refresh_picks_up_a_file_added_after_indexing(tmp_path, monkeypatch):
    from retrieval.ingest import ingest_paths
    from retrieval.retriever import Retriever

    corpus, store = _corpus_and_store(tmp_path, monkeypatch)
    plan, emb = _Plan(), _FakeEmbedder()
    ingest_paths([corpus], plan=plan, store=store, embedder=emb, pdf=False)

    (corpus / "later.md").write_text("# Later\n\nThe backup runs at 3am on Tuesdays.\n")
    stats = ingest_paths([corpus], plan=plan, store=store, embedder=emb, pdf=False)
    assert stats.files_embedded == 1 and stats.files_reused == 1

    r = Retriever(store, plan, embedder=emb, rerank_enabled=False, final_k=4)
    paths = {sc.chunk.source.path for sc in r.retrieve("when does the backup run").chunks}
    assert any("later.md" in p for p in paths)


def test_refresh_reembeds_an_edited_file_and_drops_a_deleted_one(tmp_path, monkeypatch):
    from retrieval.ingest import ingest_paths
    from retrieval.retriever import Retriever

    corpus, store = _corpus_and_store(tmp_path, monkeypatch)
    (corpus / "gone.md").write_text("# Gone\n\nThis file is about to be deleted.\n")
    plan, emb = _Plan(), _FakeEmbedder()
    ingest_paths([corpus], plan=plan, store=store, embedder=emb, pdf=False)

    (corpus / "notes.md").write_text("# Notes\n\nThe deploy key MOVED to vault B.\n")
    (corpus / "gone.md").unlink()
    stats = ingest_paths([corpus], plan=plan, store=store, embedder=emb, pdf=False)
    assert stats.files_embedded == 1 and stats.files_removed == 1

    r = Retriever(store, plan, embedder=emb, rerank_enabled=False, final_k=4)
    texts = " ".join(sc.chunk.text for sc in r.retrieve("deploy key vault").chunks)
    assert "vault B" in texts and "vault A" not in texts
    assert "gone.md" not in " ".join(
        sc.chunk.source.path for sc in r.retrieve("deleted file").chunks)


def test_chunk_is_marked_stale_when_its_file_changes_mid_session(tmp_path, monkeypatch):
    """The dangerous case: an edit *after* the retriever loaded the index.

    Nothing re-indexes here — this is what protects a live session, and it is
    why the excerpt must never be presented as the file's current contents.
    """
    from retrieval import freshness
    from retrieval.ingest import ingest_paths
    from retrieval.retriever import Retriever

    corpus, store = _corpus_and_store(tmp_path, monkeypatch)
    plan, emb = _Plan(), _FakeEmbedder()
    ingest_paths([corpus], plan=plan, store=store, embedder=emb, pdf=False)

    r = Retriever(store, plan, embedder=emb, rerank_enabled=False, final_k=4)
    assert all(sc.stale == "" for sc in r.retrieve("deploy key vault").chunks)

    (corpus / "notes.md").write_text("# Notes\n\nCompletely different contents now.\n")
    hits = r.retrieve("deploy key vault").chunks
    assert hits and all(sc.stale == freshness.CHANGED for sc in hits)

    (corpus / "notes.md").unlink()
    hits = r.retrieve("deploy key vault").chunks
    assert hits and all(sc.stale == freshness.MISSING for sc in hits)


def test_stale_excerpt_is_replaced_by_the_files_current_text(tmp_path, monkeypatch):
    """A stale hit is re-read from disk, not handed to the model as a chore.

    Asking a small model to "read the file to see what it says now" does not
    work — in a live session it went off to crontab and a web search instead of
    calling read_file on the path it had just been given. The path is known and
    the file is local, so the excerpt is refreshed here.
    """
    from orchestration.orchestrator import Orchestrator
    from retrieval.ingest import ingest_paths
    from retrieval.retriever import Retriever

    corpus, store = _corpus_and_store(tmp_path, monkeypatch)
    plan, emb = _Plan(), _FakeEmbedder()
    ingest_paths([corpus], plan=plan, store=store, embedder=emb, pdf=False)
    r = Retriever(store, plan, embedder=emb, rerank_enabled=False, final_k=4)

    orch = Orchestrator.__new__(Orchestrator)
    orch._ground, orch._retriever = True, r

    block, sources = orch._ground_query("where does the deploy key live")
    assert "vault A" in block and sources

    (corpus / "notes.md").write_text("# Notes\n\nThe deploy key MOVED to vault B.\n")
    block, sources = orch._ground_query("where does the deploy key live")
    assert "vault A" not in block, "stale excerpt was injected as current text"
    assert "vault B" in block, "the current contents were not substituted in"
    assert "notes.md" in block and sources

    # Deleted: nothing to re-read, so the model is told plainly.
    (corpus / "notes.md").unlink()
    block, _ = orch._ground_query("where does the deploy key live")
    assert "vault A" not in block and "vault B" not in block
    assert "[STALE]" in block


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_delete_last_file_clears_index_without_loading_encoder(tmp_path, monkeypatch):
    monkeypatch.setattr("retrieval.extractors.SKIP_PREFIXES", ())
    from retrieval.ingest import ingest_paths
    from retrieval.retriever import Retriever

    corpus, store = _corpus_and_store(tmp_path, monkeypatch)
    source = corpus / "demo.md"
    source.write_text("Demo guide with a unique keyword and some details.")
    emb = _FakeEmbedder()
    ingest_paths([source], plan=_Plan(), store=store, embedder=emb)
    source.unlink()
    monkeypatch.setattr(emb, "load", lambda: pytest.fail("no new passages to embed"))
    stats = ingest_paths([source], plan=_Plan(), store=store, embedder=emb)
    assert stats.files_removed == 1 and store.count_chunks() == 0
    assert not Retriever(store, _Plan(), embedder=emb).retrieve("unique keyword").chunks


def test_sparse_fallback_when_dense_encoder_is_missing(tmp_path, monkeypatch):
    from retrieval.ingest import ingest_paths
    from retrieval.retriever import Retriever

    corpus, store = _corpus_and_store(tmp_path, monkeypatch)
    source = corpus / "demo.md"
    source.write_text("Remember to adjust the display refresh rate.")
    emb = _FakeEmbedder()
    ingest_paths([source], plan=_Plan(), store=store, embedder=emb)
    def unavailable():
        raise RuntimeError("encoder unavailable")
    monkeypatch.setattr(emb, "load", unavailable)
    result = Retriever(store, _Plan(), embedder=emb).retrieve("display refresh rate")
    assert result.strategy == "sparse" and result.chunks[0].chunk.source.path == str(source)


def test_provisioned_reranker_scores_query_document_pairs_on_cpu():
    from inference.registry import ModelRegistry
    from retrieval.rerank import Reranker

    model_id = "bge-reranker-v2-m3"
    if not ModelRegistry().is_reranker_provisioned(model_id):
        pytest.skip("optional cross-encoder not provisioned")
    ranker = Reranker(True, model_id=model_id, threads=2)
    try:
        assert ranker.load(), ranker.load_error
        question = "How do I check the monitor refresh rate?"
        unrelated, relevant = ranker._score_pairs([
            (question, "Make a salad with oil and lettuce."),
            (question, "Open display settings and inspect the monitor refresh rate."),
        ])
        assert relevant > unrelated
    finally:
        ranker.close()
