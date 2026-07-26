"""Cross-encoder reranking (Architecture §24, §16 — class-gated).

"A cross-encoder rescores the top candidates as (query, chunk) pairs and returns
the top few, giving high precision on a small final context. Gated by class and
budget; disabled gracefully per §16."

On this host (class C0) the Session Plan gates reranking OFF, so retrieval returns
the fusion order directly. This module provides the gate and the interface; when a
higher class enables it, a provisioned cross-encoder (e.g. bge-reranker) rescores
here behind the same call. Absent a reranker model, it degrades gracefully to the
input order rather than failing — exactly the §16 "disable the cross-encoder;
bi-encoder results only" behaviour.
"""

from __future__ import annotations

from .models import ScoredChunk


class Reranker:
    """Class-gated cross-encoder reranker.

    Status note (important for reading retrieval results): no cross-encoder is
    manifested in the Model Registry yet, so ``_model`` is always None and
    :meth:`rerank` returns the fusion order unchanged. That is the §16
    "bi-encoder results only" path, and :attr:`available` reports it truthfully
    rather than letting `enabled=True` imply reranking is happening.
    """

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._model = None   # a cross-encoder is loaded here once one is manifested

    @property
    def available(self) -> bool:
        """True only if a cross-encoder is actually loaded and will reorder."""
        return self.enabled and self._model is not None

    def rerank(self, query: str, scored: list[ScoredChunk], top_n: int) -> tuple[list[ScoredChunk], bool]:
        """Return (reordered_top_n, did_rerank).

        When disabled (or no cross-encoder is provisioned), returns the input
        order truncated to ``top_n`` and did_rerank=False — the graceful,
        bi-encoder-only path (§16).
        """
        if not self.enabled or self._model is None:
            return scored[:top_n], False

        # (Higher-class path) score (query, chunk) pairs and reorder.
        rescored = []
        for sc in scored:
            score = self._model.score(query, sc.chunk.text)   # pragma: no cover
            rescored.append((score, sc))
        rescored.sort(key=lambda t: -t[0])
        out = [
            ScoredChunk(
                chunk=sc.chunk, score=score, dense_rank=sc.dense_rank,
                sparse_rank=sc.sparse_rank, fused_score=sc.fused_score,
                rerank_score=score)
            for score, sc in rescored[:top_n]
        ]
        return out, True
