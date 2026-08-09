"""Model manifest (Architecture §20).

The Model Registry's source of truth: for each model, its role, format, source,
cryptographic hash, and license. The **tier → model** mapping is what makes ARIA
self-optimizing without hard-coding a device choice: the manifest is a menu with
one entry per tier, and the Resource Manager decides *which* tier this particular
machine runs. A weak laptop resolves XS; this host resolved M; a big desktop, XL.

Family: Qwen2.5-Instruct (Apache-2.0, ungated), which happens to publish a model
at every tier size, so the map is 1:1 with the §15 tier table. All entries are
Q4_K_M single-file GGUFs from the well-known `bartowski` quantizer. Every SHA-256
here was pinned from Hugging Face's LFS metadata *before* any download, so the
Registry can verify integrity against a known-good hash (§20 supply-chain
integrity), not trust-on-first-use.
"""

from __future__ import annotations

from dataclasses import dataclass

_HF_RESOLVE = "https://huggingface.co/{repo}/resolve/main/{filename}"


@dataclass(frozen=True)
class ManifestEntry:
    tier: str
    role: str                      # "generation" | "draft" | "embedding" | "reranker"
    family: str
    repo: str
    filename: str
    quantization: str
    sha256: str
    size_bytes: int
    license: str

    @property
    def url(self) -> str:
        return _HF_RESOLVE.format(repo=self.repo, filename=self.filename)

    @property
    def model_id(self) -> str:
        return f"{self.family}/{self.tier}/{self.quantization}"


# Pinned generation models, one per tier (SHA-256 from HF LFS metadata).
GENERATION_MODELS: dict[str, ManifestEntry] = {
    "XS": ManifestEntry(
        "XS", "generation", "Qwen2.5-Instruct",
        "bartowski/Qwen2.5-0.5B-Instruct-GGUF", "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        "Q4_K_M", "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653",
        397808192, "apache-2.0"),
    "S": ManifestEntry(
        "S", "generation", "Qwen2.5-Instruct",
        "bartowski/Qwen2.5-1.5B-Instruct-GGUF", "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        "Q4_K_M", "1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370",
        986048768, "apache-2.0"),
    "M": ManifestEntry(
        "M", "generation", "Qwen2.5-Instruct",
        "bartowski/Qwen2.5-3B-Instruct-GGUF", "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        "Q4_K_M", "9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94",
        1929903264, "qwen-research"),
    "L": ManifestEntry(
        "L", "generation", "Qwen2.5-Instruct",
        "bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "Q4_K_M", "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423",
        4683074240, "apache-2.0"),
    "XL": ManifestEntry(
        "XL", "generation", "Qwen2.5-Instruct",
        "bartowski/Qwen2.5-14B-Instruct-GGUF", "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "Q4_K_M", "e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008",
        8988110976, "apache-2.0"),
}


# Embedding models, keyed by the identity the Provisioning Plan pins.
# bge-small-en-v1.5 as an f16 GGUF, run through the same llama.cpp backend — no
# torch, no extra runtime. Precision is f16 (not quantized) to preserve retrieval
# quality on a tiny 384-dim model.
EMBEDDING_MODELS: dict[str, ManifestEntry] = {
    "bge-small-en-v1.5": ManifestEntry(
        "-", "embedding", "bge-small-en-v1.5",
        "CompendiumLabs/bge-small-en-v1.5-gguf", "bge-small-en-v1.5-f16.gguf",
        "f16", "f0b2fef971e8366438bfd2d9aefea1b0115919389448806d290237f638bae999",
        67308128, "mit"),
}


# Cross-encoder rerankers. Unlike the bi-encoder above, this model reads the
# query and the candidate chunk *together*, which is what makes its ordering
# sharply better than cosine similarity — and also why it is only run over the
# few dozen candidates fusion already shortlisted. llama.cpp exposes it through
# rank pooling, so it needs no second runtime either.
RERANKER_MODELS: dict[str, ManifestEntry] = {
    "bge-reranker-v2-m3": ManifestEntry(
        "-", "reranker", "bge-reranker-v2-m3",
        "gpustack/bge-reranker-v2-m3-GGUF", "bge-reranker-v2-m3-Q4_K_M.gguf",
        "Q4_K_M", "e186a244ed455b4ab66ec64339ce7427a6ae13f5c0b5e544de96e50f0f8b3673",
        438376864, "apache-2.0"),
}


def entry_for_tier(tier: str) -> ManifestEntry | None:
    return GENERATION_MODELS.get(tier)


def entry_for_embedding(model_id: str) -> ManifestEntry | None:
    return EMBEDDING_MODELS.get(model_id)


def entry_for_reranker(model_id: str) -> ManifestEntry | None:
    return RERANKER_MODELS.get(model_id)
