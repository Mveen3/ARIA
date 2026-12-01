"""Embedding encoder — the pinned bi-encoder that turns text into vectors.

Runs the Provisioning-Plan-pinned embedding model (bge-small-en-v1.5) through the
same llama.cpp backend the generator uses — no torch, no second runtime. The
model is resolved through the Model Registry, so it is integrity-verified before
loading like any other artifact.

Vectors are L2-normalized, so cosine similarity is a plain inner product. bge
models want a short instruction prefixed on *queries* (not on passages) for
retrieval; we do exactly that and nothing else, keeping index-time and query-time
encodings consistent.

Two things matter for indexing a whole machine rather than one project:

  * **the GPU is used here too.** Embedding is the expensive half of ingestion,
    and it is the same kind of work generation does. Running it on the selected
    device instead of the CPU is the difference between minutes and an hour on a
    large home directory.
  * **passages are embedded in batches.** One call per chunk spends most of its
    time in call overhead; llama.cpp batches a list far more efficiently.
"""

from __future__ import annotations

import numpy as np

from inference.registry import ModelRegistry
from runtime.console import quiet_native_stderr

# bge-v1.5 retrieval instruction, applied to queries only (per the model card).
_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Chunks per embed() call. Large enough to amortize the call, small enough that
# a batch's activations stay well inside the encoder budget.
_BATCH = 32


class Embedder:
    def __init__(self, model_id: str, *, registry: ModelRegistry | None = None,
                 threads: int = 4, gpu_layers: int = 0,
                 device_env: dict[str, str] | None = None):
        self._model_id = model_id
        self._registry = registry or ModelRegistry()
        self._threads = threads
        self._gpu_layers = gpu_layers
        self._device_env = device_env or {}
        self._llm = None
        self._dim: int | None = None

    def load(self) -> int:
        """Resolve + load the pinned embedding model; return the embedding dim.

        Idempotent: callers that cannot know whether someone else already loaded
        it (an incremental refresh that only needs the model if a file actually
        changed) can call this freely without paying for a second load.
        """
        from inference.devices import apply_device_env

        if self._llm is not None and self._dim is not None:
            return self._dim
        if self._device_env:
            apply_device_env(self._device_env)
        with quiet_native_stderr():
            from llama_cpp import Llama

            path = self._registry.resolve_embedding(self._model_id)   # verifies hash
            self._llm = Llama(model_path=str(path), embedding=True,
                              n_threads=self._threads,
                              n_gpu_layers=self._gpu_layers,
                              verbose=False, **({"split_mode": 0, "main_gpu": 0} if self._gpu_layers else {}))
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

    def close(self) -> None:
        """Release the model — ingestion is done and the RAM is wanted elsewhere."""
        self._llm = None

    # -------------------------------------------------------------- internals
    def _embed_raw(self, text: str) -> list[float]:
        return self._require().embed(text)

    def _embed_many(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim or 1), dtype=np.float32)
        rows: list[list[float]] = []
        llm = self._require()
        batch_size = max(1, min(_BATCH, getattr(llm.context_params, "n_seq_max", 1)))
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            out = llm.embed(batch)
            # embed() returns a list of vectors for a list input, and a single
            # vector for a string; a one-item batch can come back either way.
            if out and isinstance(out[0], (int, float)):
                out = [out]
            rows.extend(out)
        vecs = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    def _require(self):
        if self._llm is None:
            raise RuntimeError("Embedder not loaded; call load() first.")
        return self._llm
