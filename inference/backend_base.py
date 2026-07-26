"""Backend Contract (Architecture §19).

"Backends conform to one Backend Contract behind the Gateway." The Gateway holds
a backend implementing this interface and never reaches around it; optional
backends (OpenVINO IR, ONNX encoders) implement the same contract later so the
system stays fully functional with the mandatory GGUF backend alone (§19
backend-independence invariant).

The contract is deliberately low-level (tokens, eval, sample, state) — the
Prefix-KV cache and streaming/boundary logic live in the Gateway on top of it, so
every backend gets them for free.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .models import ModelMetadata


class Backend(ABC):
    """Minimal engine surface the Gateway builds on."""

    @abstractmethod
    def load(self, model_path: str, *, context_length: int, threads: int,
             gpu_layers: int, lora_path: str | None = None) -> None:
        """Load a model file onto the configured compute target(s).

        ``gpu_layers`` is the accelerator offload count from the Session Plan
        (§15); ``lora_path`` optionally applies a task adapter at load time (§21).
        """

    @abstractmethod
    def unload(self) -> None:
        ...

    @abstractmethod
    def metadata(self) -> ModelMetadata:
        """Real model metadata read from the file header (§19)."""

    @abstractmethod
    def tokenize(self, text: str, *, add_bos: bool = False, special: bool = False) -> list[int]:
        """Tokenize text. ``special=True`` parses ChatML/control tokens
        (``<|im_start|>``…) as their real special-token ids rather than literal text."""
        ...

    @abstractmethod
    def detokenize(self, tokens: list[int]) -> str:
        ...

    @abstractmethod
    def reset(self) -> None:
        """Clear the KV/context state to position 0."""

    @abstractmethod
    def eval(self, tokens: list[int]) -> None:
        """Evaluate tokens, advancing the KV cache (prefill / prompt processing)."""

    @abstractmethod
    def sample(self) -> int:
        """Sample the next token id from the current logits."""

    @abstractmethod
    def accept(self, token: int) -> None:
        """Feed a sampled token back in to advance one decode step."""

    @abstractmethod
    def save_state(self) -> Any:
        """Snapshot the current KV/context state (for the Prefix-KV cache, §18)."""

    @abstractmethod
    def load_state(self, state: Any) -> None:
        """Restore a previously saved KV/context state."""

    @property
    @abstractmethod
    def eos_token_id(self) -> int | None:
        ...

    @property
    @abstractmethod
    def n_ctx(self) -> int:
        ...
