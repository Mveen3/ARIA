"""Representative per-tier model architecture (for KV-cache math).

Context-length selection needs the KV footprint, which depends on model metadata:
"layer count, key/value head count, head dimension, cache element size, context
length" (§15). The *real* metadata comes from the GGUF header once the Inference
Gateway exists (Phase 4, ``model_metadata()`` in §19). Until then, Phase 3 uses
these **representative** architectures — typical values for well-known
open-weights models at each tier — so the KV math is concrete and testable.

They are estimates, flagged as such wherever a plan reports KV footprint. Phase 4
replaces them with the loaded model's actual metadata behind the same math.

KV footprint per token = 2 (K and V) · n_layers · n_kv_heads · head_dim · elem.
Grouped-query attention (small n_kv_heads) is assumed where modern models use it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelArch:
    tier: str
    n_layers: int
    n_kv_heads: int          # KV heads (GQA) — drives KV cache size, not the query heads
    head_dim: int
    reference: str           # the real model this is modeled on (documentation only)


# Representative decoder-only transformer configs per §15 tier.
_ARCH_BY_TIER: dict[str, ModelArch] = {
    "XS": ModelArch("XS", n_layers=24, n_kv_heads=2, head_dim=64, reference="Qwen2.5-0.5B-like"),
    "S": ModelArch("S", n_layers=28, n_kv_heads=2, head_dim=128, reference="Qwen2.5-1.5B-like"),
    "M": ModelArch("M", n_layers=36, n_kv_heads=2, head_dim=128, reference="Qwen2.5-3B-like"),
    "L": ModelArch("L", n_layers=28, n_kv_heads=4, head_dim=128, reference="Qwen2.5-7B"),
    "XL": ModelArch("XL", n_layers=48, n_kv_heads=8, head_dim=128, reference="Qwen2.5-14B-like"),
}


def arch_for(tier: str) -> ModelArch | None:
    return _ARCH_BY_TIER.get(tier)


def kv_bytes_per_token(arch: ModelArch | None, element_bytes: int) -> int:
    """KV-cache bytes consumed by ONE token of context for this architecture."""
    if arch is None:
        return 0
    return 2 * arch.n_layers * arch.n_kv_heads * arch.head_dim * element_bytes


def kv_footprint_bytes(arch: ModelArch, context_length: int, element_bytes: int) -> int:
    """Total KV-cache footprint for a full context window (§15 KV_footprint)."""
    return kv_bytes_per_token(arch, element_bytes) * context_length
