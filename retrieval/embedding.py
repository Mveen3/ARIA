"""Embedding encoder (Architecture §23, pinned embedding model).

Runs the Provisioning-Plan-pinned embedding model (bge-small-en-v1.5) through the
same llama.cpp backend the generator uses — no torch, no second runtime. The
model is resolved through the Model Registry, so it is integrity-verified before
loading like any other artifact (§20).

Vectors are L2-normalized, so cosine similarity is a plain inner product (§23:
"Similarity is cosine via inner product on normalized vectors"). bge models want
a short instruction prefixed on *queries* (not on passages) for retrieval; we do
exactly that and nothing else, keeping index-time and query-time encodings
consistent.
"""

from __future__ import annotations

import numpy as np

from inference.registry import ModelRegistry

# bge-v1.5 retrieval instruction, applied to queries only (per the model card).
_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_id: str, *, registry: ModelRegistry | None = None,
                 threads: int = 4):
        self._model_id = model_id
        self._registry = registry or ModelRegistry()
        self._threads = threads
        self._llm = None
        self._dim: int | None = None

    def load(self) -> int:
        """Resolve + load the pinned embedding model; return the embedding dim."""
        from llama_cpp import Llama

        path = self._registry.resolve_embedding(self._model_id)   # verifies hash
        self._llm = Llama(model_path=str(path), embedding=True,
                          n_threads=self._threads, verbose=False)
        self._dim = len(self._embed_raw("dimension probe"))
        return self._dim

    @property
    def dim(self) -> int:
        if self._dim is None:
            raise RuntimeError("Embedder not loaded; call load() first.")
        return self._dim

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Encode index-time passages → (n, dim) float32, L2-normalized."""
        return self._embed_many(texts)

    def embed_query(self, text: str) -> np.ndarray:
        """Encode a query (with the bge instruction) → (dim,) float32, normalized."""
        return self._embed_many([_QUERY_INSTRUCTION + text])[0]

    # -------------------------------------------------------------- internals
    def _embed_raw(self, text: str) -> list[float]:
        return self._require().embed(text)

    def _embed_many(self, texts: list[str]) -> np.ndarray:
        vecs = np.asarray([self._require().embed(t) for t in texts], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    def _require(self):
        if self._llm is None:
            raise RuntimeError("Embedder not loaded; call load() first.")
        return self._llm
