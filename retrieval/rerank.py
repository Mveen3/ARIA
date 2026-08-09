"""Cross-encoder reranking — the precision step after fusion.

Fusion orders candidates by how a *bi-encoder* placed the query and each chunk
independently in vector space. A cross-encoder reads the pair together and
scores their actual relationship, which is markedly better at separating "this
chunk mentions the words" from "this chunk answers the question". It is also far
more expensive, which is why it only ever sees the few dozen candidates fusion
already shortlisted, never the whole index.

This used to be a stub: the class existed, the gate existed, and ``_model`` was
always ``None``, so a plan reporting ``reranking: on`` reordered nothing. It now
loads the pinned cross-encoder through llama.cpp's rank pooling — the same
runtime as everything else, no second framework — and falls back to the fusion
order if anything about that fails. A reranker that cannot load is a quality
regression, not an outage.
"""

from __future__ import annotations

from runtime.console import console, quiet_native_stderr

from .models import ScoredChunk

# Rank pooling attaches the model's classification head to the graph, so the
# "embedding" llama.cpp returns for a query/document pair is its relevance score.
_POOLING_TYPE_RANK = 4

# Cross-encoders are quadratic in sequence length and we only need enough of a
# chunk to judge relevance; truncating keeps a rerank pass in the tens of ms.
_MAX_DOC_CHARS = 1200


class Reranker:
    """Class-gated cross-encoder reranker over the fusion shortlist."""

    def __init__(self, enabled: bool, *, model_id: str = "", registry=None,
                 threads: int = 4, gpu_layers: int = 0,
                 device_env: dict[str, str] | None = None):
        self.enabled = enabled
        self._model_id = model_id
        self._registry = registry
        self._threads = threads
        self._gpu_layers = gpu_layers
        self._device_env = device_env or {}
        self._model = None
        self._load_error = ""

    # ------------------------------------------------------------------ load
    def load(self) -> bool:
        """Load the cross-encoder. Returns True if it is ready to score."""
        if self._model is not None:
            return True
        if not self.enabled or not self._model_id:
            return False
        try:
            from inference.devices import apply_device_env
            from inference.registry import ModelRegistry

            registry = self._registry or ModelRegistry()
            if self._device_env:
                apply_device_env(self._device_env)
            with quiet_native_stderr():
                from llama_cpp import Llama

                path = registry.resolve_reranker(self._model_id)
                self._model = Llama(
                    model_path=str(path), embedding=True,
                    pooling_type=_POOLING_TYPE_RANK,
                    n_threads=self._threads, n_gpu_layers=self._gpu_layers,
                    split_mode=0, main_gpu=0, verbose=False)
            return True
        except Exception as exc:                      # any failure → fusion order
            self._load_error = f"{type(exc).__name__}: {exc}"
            console.detail(f"cross-encoder unavailable ({self._load_error}); "
                           "using fusion order.")
            self._model = None
            return False

    @property
    def available(self) -> bool:
        """True only if a cross-encoder is actually loaded and will reorder."""
        return self.enabled and self._model is not None

    @property
    def load_error(self) -> str:
        return self._load_error

    # ----------------------------------------------------------------- score
    def rerank(self, query: str, scored: list[ScoredChunk], top_n: int,
               ) -> tuple[list[ScoredChunk], bool]:
        """Return (reordered_top_n, did_rerank).

        When disabled, unloadable, or if scoring throws, returns the input order
        truncated to ``top_n`` and did_rerank=False — the graceful bi-encoder-only
        path.
        """
        if not self.enabled or not scored:
            return scored[:top_n], False
        if self._model is None and not self.load():
            return scored[:top_n], False

        try:
            pairs = [(query, sc.chunk.text[:_MAX_DOC_CHARS]) for sc in scored]
            scores = self._score_pairs(pairs)
        except Exception as exc:
            console.detail(f"rerank failed ({type(exc).__name__}: {exc}); "
                           "keeping fusion order.")
            return scored[:top_n], False

        ranked = sorted(zip(scores, scored, strict=True), key=lambda t: -t[0])
        out = [
            ScoredChunk(
                chunk=sc.chunk, score=float(score), dense_rank=sc.dense_rank,
                sparse_rank=sc.sparse_rank, fused_score=sc.fused_score,
                rerank_score=float(score))
            for score, sc in ranked[:top_n]
        ]
        return out, True

    def _score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Relevance score per (query, document) pair via rank pooling."""
        texts = [f"{query}\n{document}" for query, document in pairs]
        out = self._model.embed(texts)
        scores: list[float] = []
        for item in out:
            # Rank pooling yields a single logit; be tolerant of it arriving
            # wrapped in a one-element sequence.
            while isinstance(item, (list, tuple)):
                item = item[0]
            scores.append(float(item))
        return scores

    def close(self) -> None:
        self._model = None
