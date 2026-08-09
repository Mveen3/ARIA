"""Inference Subsystem — loading and running the model.

Loads and runs the selected model through the mandatory GGUF backend and exposes
ONE stable interface — the Inference Gateway — to the rest of the system,
regardless of which backend is active.

The mandatory path, end to end:
  * Model Registry: manifested, integrity-verified model artifacts.
  * GGUF backend via llama.cpp, behind the Backend Contract.
  * Inference Gateway: load / metadata / tokenize / prefill / stream / cancel.
  * Prefix-KV Cache: reuse the KV of a stable prompt prefix across steps.
  * Streaming: incremental tokens + tool-call / final-answer boundaries.

Optional backends and extensions are added behind this same interface only
afterward.

Public entry points:

    from inference import InferenceGateway, ModelRegistry
"""

from .gateway import InferenceGateway
from .registry import ModelRegistry

__all__ = ["InferenceGateway", "ModelRegistry"]
