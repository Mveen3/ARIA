# ARIA Phase 5 — Knowledge & Retrieval: Usage & Expected Behaviour

Operator guide for **Phase 5**: the **Knowledge & Retrieval** subsystem. It turns
folders you choose into a local, searchable knowledge base and returns small sets
of **source-tagged** chunks — the foundation for answering over your own docs and
code.

> **What Phase 5 does.** `index` ingests the files you point it at (extract →
> chunk → embed with the pinned model → dense + sparse indices, schema-stamped).
> `search` classifies your query, runs the right strategy (sparse / dense /
> hybrid), fuses results, and returns ranked chunks with exact source locations.
> Everything is local; nothing is uploaded.

> **Consent & privacy.** Nothing is indexed unless you point at it. Indices live
> under `data/index/` (gitignored, never synced). The only model download is the
> tiny pinned embedding model (~64 MB), integrity-verified like every artifact.

---

## 1. Build an index

```bash
conda activate aria

# Index the ARIA project itself (docs + code) — the corpus you chose
python cli.py index . --name aria

# …or index your own folder(s)
python cli.py index ~/notes ~/projects/myapp --name mywork

# Skip PDFs if you don't want them
python cli.py index ~/docs --no-pdf
```

First run downloads the pinned `bge-small-en-v1.5` embedding model if needed,
then embeds every chunk. **Re-running is incremental**: unchanged files reuse
their vectors (no re-embed), so subsequent indexing is near-instant.

Supported formats: text, Markdown, code (structure-aware), and **PDF** (your
choice this phase).

## 2. Search

```bash
# Exact symbol → lexical/sparse (sub-millisecond)
python cli.py search "reciprocal_rank_fusion" --name aria

# A concept → dense/hybrid semantic retrieval
python cli.py search "how does the memory watchdog trim context" --name aria

# JSON output (the contract the agent will consume in Phase 6)
python cli.py search "capability class" --name aria --json -k 8
```

---

## 3. Expected behaviour on your machine

Indexing the ARIA repo produces ~**89 files → ~410 chunks** in ~75 s (embedding
410 chunks on CPU). Then:

```
$ python cli.py search "reciprocal_rank_fusion" --name aria
 Query: 'reciprocal_rank_fusion'
 type: lexical · strategy: sparse · reranked: False
 latency: 0.3 ms  (embed 0.0 · dense 0.0 · sparse 0.2 · fuse 0.0 · rerank 0.0)
 note: Reranking is gated off at this Capability Class (bi-encoder order).

#1  score=20.69  (code/python)  dense_rank=None sparse_rank=0
    retrieval/fusion.py:14-22  [def reciprocal_rank_fusion]
    def reciprocal_rank_fusion( ranked_lists: list[list[int]], ... ) -> ...
```

### How to read it

- **The query pipeline picks the strategy for you (§24).** A code symbol like
  `reciprocal_rank_fusion` is classified **lexical** → **sparse (BM25)**, which
  finds the exact definition instantly. A conceptual question is **factoid/complex**
  → **dense** (or **hybrid**), which matches by meaning, not keywords.

- **Every result is source-tagged.** `path:start-end [section]` — for code the
  section is the `def`/`class` name; for prose it's the Markdown heading path. This
  is what lets the assistant *cite* where an answer came from.

- **`reranked: False` at C0.** The cross-encoder reranker is gated to higher
  Capability Classes; at C0 you get the fused bi-encoder order (the note says so).
  On a C1+ machine the same command would rerank for extra precision.

- **Latency breakdown.** Sparse search over 410 chunks is sub-millisecond; a dense
  query spends most of its ~200 ms embedding the query text through bge on CPU,
  then ~3 ms on the actual vector search. The per-stage numbers are in the output
  (and the JSON) for the observability layer.

### Incremental & integrity

```bash
python cli.py index . --name aria      # 2nd run: "0 embedded, 89 reused" in ~0.2 s
```

- **Incremental (§23):** file fingerprints mean only changed/new files are
  re-embedded; deletions drop their chunks.
- **Compatibility Guard (§24):** an index is stamped with its embedding model +
  schema. If those ever differ from your Provisioning Plan, `search` **refuses**
  to run and tells you to rebuild — so a query vector is never compared against an
  index built by a different model.

---

## 4. Self-test

```bash
conda activate aria
python -m pytest tests/ -q      # Phases 1–5; the retrieval tests use a fake embedder (no model needed)
```

---

## 5. What this unlocks

- **Phase 6 (Orchestrator)** exposes this as the `retrieve` tool inside the
  reason–act loop, and places retrieved chunks into the **stable prefix** so the
  Phase-4 Prefix-KV cache pays off across a document conversation.
- Higher-class machines automatically gain **reranking** and the optional **HyDE /
  multi-hop** strategies, all behind the same `search` interface.
