# ARIA Phase 5 — Knowledge & Retrieval: Technical Explanation

What Phase 5 implements and why. Section numbers (`§n`) refer to
`Ref_Matarials/ARIA_Architecture.md`.

Phase 5 is **Build Order step 5** (§32):

> *Knowledge & Retrieval → Ingestion with pinned embedding model and schema
> stamping; dense, then sparse, then fusion, then reranker; the Compatibility
> Guard; tombstone-and-compact maintenance.*

---

## 1. The shape of it

Turn the user's own documents and code into a local knowledge base and, per
query, return a small set of highly relevant, **source-tagged** chunks (§22). Two
flows:

- **Ingestion** (`index`): extract → chunk → embed (pinned model) → dense +
  sparse indices, schema-stamped, incremental.
- **Retrieval** (`search`): guard → classify → strategy → dense/sparse → fuse →
  (gated) rerank → top-k source-tagged chunks + latency.

Everything is local; nothing is uploaded (§22).

---

## 2. Code map

```
retrieval/
├── models.py          # Chunk, SourceMetadata, ScoredChunk, IndexStamp, RetrievalResult
├── extractors.py      # text / markdown / code / PDF → normalized text + metadata
├── tokenization.py    # code-aware tokenizer for BM25 (keeps identifiers whole)
├── chunking.py        # prose sentence-window + structure-aware code (§23)
├── embedding.py       # bge-small via llama.cpp embedding mode, L2-normalized
├── dense_index.py     # numpy memmap matrix, exact cosine, tombstone/compact
├── sparse_index.py    # hand-rolled Okapi BM25, tombstone
├── fusion.py          # Reciprocal Rank Fusion
├── query_pipeline.py  # cheap query classification + strategy selection (§24)
├── rerank.py          # cross-encoder reranker, class-gated (§24, §16)
├── guard.py           # Index Compatibility Guard (§24)
├── store.py           # on-disk layout (vectors, bm25, chunks, fingerprints, stamp)
├── ingest.py          # the Ingestion Pipeline (§23)
└── retriever.py       # the retrieve() orchestrator (§24)
```

---

## 3. Ingestion (`ingest.py`, `extractors.py`, `chunking.py`, §23)

**Extraction.** Format-appropriate extractors normalize each file to text plus
metadata; code files retain their language. Text/Markdown/code are pure stdlib;
PDF uses `pypdf`. New formats are a sanctioned extension point (§32) — add an
extractor behind the `ExtractedDoc` contract.

**Chunking.** Prose uses **sentence-window** chunking: whole sentences accumulate
to a target size (`chunk_prose_tokens` from the Provisioning Plan) with a small
overlap, and each chunk records the current **Markdown heading path** as its
section. Code uses **structure-aware** chunking: Python via the `ast` module
(one chunk per top-level `def`/`class`, plus the module preamble), other languages
via a line-window fallback so nothing is unsupported. Chunk parameters come from
the pinned plan and are immutable for the life of the index.

**Embedding.** The pinned `bge-small-en-v1.5` runs through the **same llama.cpp
backend** as generation (`embedding=True`) — no torch, no second runtime. Vectors
are L2-normalized so cosine is a plain inner product (§23). The model is resolved
through the Model Registry, so it is integrity-verified before loading like any
artifact (§20).

**Incremental (§23).** Each file's content hash is a fingerprint. On re-ingest,
unchanged files **reuse their existing vectors** (embedding is the expensive
step); changed/new files are re-chunked and re-embedded; removed files' chunks are
dropped. On your machine a no-op re-index of the repo is ~0.2 s vs ~75 s for the
first build — that gap is the whole point.

**Stamping.** Every index is written with an `IndexStamp` (schema version,
embedding model id/version, dim, chunk params) — the thing the Compatibility Guard
checks.

---

## 4. The two indices (`dense_index.py`, `sparse_index.py`, §23)

**Dense.** Embeddings are one contiguous float32 matrix on disk, loaded with
`np.load(..., mmap_mode="r")` — **memory-mapped**, so only touched pages are paged
in and the bulk is elastic OS page cache, exactly as §14 budgets for. Search is
exact cosine (`vectors @ query`, rows normalized) with tombstoned rows masked to
`-inf`. This is the spec's "exact search for small corpora"; an approximate
(IVF-class) structure for large corpora slots in behind the same interface later.

**Sparse.** A hand-rolled Okapi **BM25** (k1=1.5, b=0.75) over the code-aware
tokenizer. That tokenizer keeps `get_user_id`, `std::vector`, `v1.2` and
`kebab-case` **whole** while also emitting their sub-parts, so both the exact
identifier and its pieces match — the spec's "preserves technical terms,
identifiers, hyphenated tokens, and code symbols intact" (§23).

Both indices use **tombstone-and-compact** for deletions (§23): mark rows dead,
rewrite without them on compaction. Because ingest reassembles the surviving rows
each run, the persisted index stays compact.

---

## 5. Retrieval (`retriever.py`, `query_pipeline.py`, `fusion.py`, §24)

**Compatibility Guard first (§24).** Before any query, `guard.check` compares the
index stamp against the current Provisioning Plan. A dense vector from embedding
model A is meaningless against an index built with model B — the similarities
would be silently wrong — so a mismatch **blocks** retrieval with a clear
"rebuild" message instead of returning garbage. (Verified live: tampering the
stamp's `embedding_model_id` makes `search` refuse.)

**Query classification (§24).** Cheap regex/length heuristics label the query:

| Type | Signal | Strategy |
|---|---|---|
| lexical | code symbols, identifiers, locators, quotes; short | sparse (BM25) |
| complex | comparisons/trade-offs, long/multi-clause | hybrid + rerank |
| factoid | everything else | dense + rerank |

A model-based classifier is an optional extension, never a core dependency.

**Fusion (§24).** When both retrievers run, their ranked lists are merged by
**Reciprocal Rank Fusion** — rank-based, so no score calibration is needed between
BM25 and cosine. Each result carries its `dense_rank` and `sparse_rank` for
transparency.

**Reranking (§24, §16).** The cross-encoder reranker is **class-gated**: the
Session Plan turns it off at C0, so retrieval returns the fused bi-encoder order
(the result notes this). On C1+ a provisioned cross-encoder rescores (query, chunk)
pairs behind the same call; absent a reranker model it degrades gracefully to the
input order — the §16 "bi-encoder results only" behaviour.

**Output contract (§24).** `RetrievalResult` carries the ranked `ScoredChunk`s
(text + source metadata + scores + per-retriever ranks) and a **per-stage latency
breakdown**, both for the caller and the observability layer.

---

## 6. How this satisfies the Phase-5 acceptance bar

| Requirement (§22–§24, §33) | Where it's met |
|---|---|
| Ingestion with pinned embedding model + schema stamping | `ingest.py` + `guard.make_stamp` |
| Dense (vector) then sparse (BM25) | `dense_index.py`, `sparse_index.py` |
| Fusion then reranker | `fusion.py`, `rerank.py` (gated) |
| Index Compatibility Guard blocks on mismatch (§33.3) | `guard.check`; verified live + `test_guard_blocks_*` |
| Tombstone-and-compact maintenance | `tombstone()` / `compact()` on both indices |
| Incremental (only changed files re-embedded) | fingerprint reuse in `ingest.py`; `test_end_to_end` |
| Source-tagged chunks + latency breakdown | `RetrievalResult` / `render.py` |
| Never uploads | pure local files + local llama.cpp; no sockets |

---

## 7. Deliberate limitations (and who fixes them)

- **Exact dense search only.** Correct and fast for personal-scale corpora; an
  approximate IVF index for very large corpora is a later addition behind the same
  `DenseIndex` interface (§23).
- **Reranker is gated off at C0.** By design — the interface and gate are in place;
  a cross-encoder is provisioned and enabled on higher classes.
- **HyDE / multi-hop not built.** Optional, higher-class extensions (§24), deferred
  to Phase 8 behind the Query Pipeline contract.
- **Retrieval isn't wired into generation yet.** That's the Orchestrator's job
  (Phase 6): expose `retrieve` as a tool and inject chunks into the stable prefix.
