"""Inference Subsystem (Architecture §18–§21, Build Order Phase 4).

Loads and runs the selected model through the mandatory GGUF backend and exposes
ONE stable interface — the Inference Gateway — to the rest of the system,
regardless of which backend is active.

Phase 4 delivers the mandatory path end-to-end (CPU first):
  * Model Registry (§20): manifested, integrity-verified model artifacts.
  * GGUF backend (§19) via llama.cpp, behind the Backend Contract.
  * Inference Gateway (§19): load / metadata / tokenize / prefill / stream / cancel.
  * Prefix-KV Cache (§18): reuse the KV of a stable prompt prefix across steps.
  * Streaming (§18): incremental tokens + tool-call / final-answer boundaries.

Optional backends and extensions (§21) are added behind this same interface only
afterward.

Public entry points:

    from inference import InferenceGateway, ModelRegistry
"""

from .gateway import InferenceGateway
from .registry import ModelRegistry

__all__ = ["InferenceGateway", "ModelRegistry"]
