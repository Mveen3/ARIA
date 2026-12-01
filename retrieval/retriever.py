"""Retriever orchestrator.

The `retrieve` operation end to end: classify the query, run the chosen strategy
(sparse / dense / hybrid), fuse with RRF, optionally rerank (class-gated), and
return a small set of reranked, source-tagged chunks plus a per-stage latency
breakdown — the output contract.

Before any query it runs the Index Compatibility Guard: a query is only ever
answered against an index built by the same embedding model and parameters as the
current Provisioning Plan.
"""

from __future__ import annotations

import dataclasses
import time

import re

from runtime.privacy import is_secret_path
from resource_manager.models import ProvisioningPlan

from . import freshness, guard, query_pipeline
from .dense_index import DenseIndex
from .embedding import Embedder
from .fusion import reciprocal_rank_fusion
from .models import RetrievalResult, ScoredChunk, StageLatency
from .rerank import Reranker
from .sparse_index import SparseIndex
from .store import IndexStore


class Retriever:
    def __init__(
        self,
        store: IndexStore,
        plan: ProvisioningPlan,
        *,
        embedder: Embedder,
        rerank_enabled: bool = False,
        candidates: int = 40,
        final_k: int = 6,
        rrf_k: int = 60,
        hyde_enabled: bool = False,
        multi_hop_enabled: bool = False,
        gateway=None,
        expansion_tokens: int = 64,
        threads: int = 4,
        reranker_model_id: str = "",
        reranker_gpu_layers: int = 0,
        device_env: dict[str, str] | None = None,
    ):
        self._store = store
        self._plan = plan
        self._embedder = embedder
        self._reranker = Reranker(
            rerank_enabled, model_id=reranker_model_id, threads=threads,
            gpu_layers=reranker_gpu_layers, device_env=device_env)
        self._candidates = candidates
        self._final_k = final_k
        self._rrf_k = rrf_k
        # Optional strategies. They need the generation model to draft a
        # hypothetical answer / decompose a question, so they are only live when a
        # gateway is supplied AND self-tuning measured them to win here.
        self._hyde = hyde_enabled and gateway is not None
        self._multi_hop = multi_hop_enabled and gateway is not None
        self._gateway = gateway
        self._expansion_tokens = expansion_tokens

        stamp = store.read_stamp()
        if stamp is None:
            raise guard.IndexIncompatibleError(
                f"No index found at {store.dir}. Build one first (ingest).")
        guard.check(stamp, plan)                 # — block on mismatch

        self._chunks = store.read_chunks()
        # Recorded at ingestion; compared against `stat` on the few chunks that
        # actually reach the model. Cheap enough to do on every query, which is
        # what keeps an edited file from being quoted from the snapshot.
        self._file_states = store.read_file_states()
        self._dense = DenseIndex(store.dir)
        self._sparse = SparseIndex(store.dir)
        self._sparse.load()
        self._embedder_loaded = False

    def retrieve(self, query: str, *, k: int | None = None,
                 _allow_extensions: bool = True) -> RetrievalResult:
        k = k or self._final_k
        t_start = time.perf_counter()

        t = time.perf_counter()
        qtype = query_pipeline.classify(query)
        strategy = query_pipeline.strategy_for(qtype)
        classify_ms = _ms(t)
        if not self._chunks:
            return RetrievalResult(query=query, query_type=qtype, strategy=strategy, chunks=(),
                                   reranked=False, latency=StageLatency(total_ms=round(_ms(t_start), 2)))

        # --- optional strategies, only when enabled AND measured to win ---
        # `_allow_extensions` stops the recursion: sub-question retrievals run the
        # plain path.
        if _allow_extensions and self._multi_hop and qtype == "complex":
            return self._retrieve_multi_hop(query, k, t_start)
        if _allow_extensions and not self._multi_hop and qtype == "complex":
            parts = [q.strip() for q in re.split(r"\s+and\s+(?=(?:how|why|when|what|which)\b)|[?;]\s*", query, flags=re.I) if len(q.split()) >= 3]
            if len(parts) > 1:
                return self._retrieve_multi_hop(query, k, t_start, parts[:2])

        embed_query_text = query
        extension_notes: list[str] = []
        hyde_ms = 0.0
        if _allow_extensions and self._hyde and qtype in ("factoid", "complex"):
            t = time.perf_counter()
            from .extensions import hyde_expand, hyde_query

            try:
                hypo = hyde_expand(query, self._gateway, max_tokens=self._expansion_tokens)
                embed_query_text = hyde_query(query, hypo)
                extension_notes.append("HyDE: retrieved on a drafted hypothetical answer.")
            except Exception:
                pass                       # never let an optional strategy break retrieval
            hyde_ms = _ms(t)

        dense_hits: list[tuple[int, float]] = []
        sparse_hits: list[tuple[int, float]] = []
        embed_ms = dense_ms = sparse_ms = 0.0

        want_dense = strategy in ("dense+rerank", "hybrid+rerank", "hybrid")
        want_sparse = strategy in ("sparse", "hybrid+rerank", "hybrid")

        if want_dense:
            t = time.perf_counter()
            try:
                self._ensure_embedder()
                qvec = self._embedder.embed_query(embed_query_text)
                embed_ms = _ms(t) + hyde_ms
                t = time.perf_counter()
                dense_hits = self._dense.search(qvec, self._candidates)
                dense_ms = _ms(t)
            except (OSError, RuntimeError, ValueError, MemoryError) as exc:
                want_dense, want_sparse = False, True
                strategy = "sparse"
                extension_notes.append(f"Using BM25 because dense retrieval failed ({type(exc).__name__}).")

        if want_sparse:
            t = time.perf_counter()
            sparse_hits = self._sparse.search(query, self._candidates)
            sparse_ms = _ms(t)

        # Fuse (or take the single list) → ordered candidate rows.
        t = time.perf_counter()
        dense_rank = {doc: r for r, (doc, _) in enumerate(dense_hits)}
        sparse_rank = {doc: r for r, (doc, _) in enumerate(sparse_hits)}
        if want_dense and want_sparse:
            fused = reciprocal_rank_fusion(
                [[d for d, _ in dense_hits], [d for d, _ in sparse_hits]], k=self._rrf_k)
        elif want_dense:
            fused = [(d, s) for d, s in dense_hits]
        else:
            fused = [(d, s) for d, s in sparse_hits]
        fuse_ms = _ms(t)

        candidates = []
        for doc_id, score in fused[: self._candidates]:
            if 0 <= doc_id < len(self._chunks) and not is_secret_path(self._chunks[doc_id].source.path):
                candidates.append(ScoredChunk(
                    chunk=self._chunks[doc_id], score=float(score),
                    dense_rank=dense_rank.get(doc_id),
                    sparse_rank=sparse_rank.get(doc_id),
                    fused_score=float(score)))

        # Rerank (class-gated) then truncate to k.
        t = time.perf_counter()
        top, did_rerank = self._reranker.rerank(query, candidates, k)
        rerank_ms = _ms(t)
        if not did_rerank:
            top = candidates[:k]

        notes = list(extension_notes)
        if not did_rerank and self._reranker.enabled:
            notes.append(
                "Cross-encoder unavailable "
                f"({self._reranker.load_error or 'not provisioned'}); "
                "returning the fusion order.")

        top = self._mark_stale(top)
        return RetrievalResult(
            query=query, query_type=qtype, strategy=strategy,
            chunks=tuple(top), reranked=did_rerank,
            latency=StageLatency(
                classify_ms=round(classify_ms, 2), embed_query_ms=round(embed_ms, 2),
                dense_ms=round(dense_ms, 2), sparse_ms=round(sparse_ms, 2),
                fuse_ms=round(fuse_ms, 2), rerank_ms=round(rerank_ms, 2),
                total_ms=round(_ms(t_start), 2)),
            notes=tuple(notes))

    # ------------------------------------------------------------- multi-hop
    def _retrieve_multi_hop(self, query: str, k: int, t_start: float, subs=None) -> RetrievalResult:
        """Split a complex question, retrieve per sub-question, merge by RRF."""
        from .extensions import decompose, merge_multihop

        if subs is None:
            try:
                subs = decompose(query, self._gateway, max_tokens=self._expansion_tokens)
            except Exception:
                subs = [query]
        # Sub-questions run the PLAIN path (no further expansion/decomposition).
        results = [self.retrieve(s, k=k, _allow_extensions=False) for s in subs]
        merged = tuple(self._mark_stale(list(merge_multihop(results, k=k, rrf_k=self._rrf_k))))
        return RetrievalResult(
            query=query, query_type="complex", strategy="multi-hop+hybrid",
            chunks=merged, reranked=any(r.reranked for r in results),
            latency=StageLatency(total_ms=round(_ms(t_start), 2)),
            notes=(f"Multi-hop: decomposed into {len(subs)} sub-question(s).",))

    # ------------------------------------------------------------ freshness
    def _mark_stale(self, scored: list[ScoredChunk]) -> list[ScoredChunk]:
        """Flag chunks whose source file has changed or gone since indexing.

        Costs one ``stat`` per distinct path among the handful being returned.
        Nothing is dropped here — a stale hit is still the right *pointer*, and
        deleting it would lose the one useful thing it carries. The caller
        decides how to present it; what must not happen is the excerpt being
        shown as current text.
        """
        if not scored or not self._file_states:
            return scored
        stale = freshness.stale_sources(
            (sc.chunk.source.path for sc in scored), self._file_states)
        if not stale:
            return scored
        return [dataclasses.replace(sc, stale=stale[sc.chunk.source.path])
                if sc.chunk.source.path in stale else sc
                for sc in scored]

    def close(self) -> None:
        self._reranker.close()
        self._embedder.close()

    def _ensure_embedder(self) -> None:
        if not self._embedder_loaded:
            self._embedder.load()
            self._embedder_loaded = True


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0
