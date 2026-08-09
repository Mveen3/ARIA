"""Backend Contract.

Every backend implements this interface and the Gateway never reaches around it,
so optional backends (OpenVINO IR, ONNX encoders) can be added later without the
rest of the system noticing, and everything stays fully functional with the
GGUF backend alone.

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

        ``gpu_layers`` is the accelerator offload count from the Session Plan; ``lora_path`` optionally applies a task adapter at load time.
        """

    @abstractmethod
    def unload(self) -> None:
        ...

    @abstractmethod
    def metadata(self) -> ModelMetadata:
        """Real model metadata read from the file header."""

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
        """Snapshot the current KV/context state, for the Prefix-KV cache."""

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
