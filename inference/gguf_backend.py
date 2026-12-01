"""GGUF backend via llama.cpp — the one backend a complete ARIA needs.

Wraps llama-cpp-python behind the Backend Contract. It reads *real* model
metadata from the GGUF header — the values the Resource Manager could only
estimate — and exposes the low-level eval/sample/state surface the Gateway
builds Prefix-KV caching and streaming on.

Device selection happens **before** this class is ever imported: ggml fixes its
device list when the shared library loads, so :mod:`inference.devices` pins the
chosen GPU through the environment first. By the time a model is loaded here,
"device 0" means exactly one thing.
"""

from __future__ import annotations

from typing import Any

from runtime.console import quiet_native_stderr

from .backend_base import Backend
from .models import ModelMetadata


class GGUFBackend(Backend):
    """The mandatory GGUF backend.

    ``gpu_layers > 0`` offloads that many transformer layers to the pinned
    device, which only does anything if the installed llama.cpp build has a GPU
    path compiled in. On a CPU-only build the parameter is inert, which is why
    :meth:`supports_gpu_offload` exists: the Resource Manager must not plan an
    offload the runtime cannot honour.
    """

    def __init__(self) -> None:
        self._llm: Any = None
        self._lora_path: str | None = None

    @staticmethod
    def supports_gpu_offload() -> bool:
        """True if this llama.cpp build can actually offload layers.

        The *call* has to be inside the quiet block, not just the import: asking
        llama.cpp whether it can offload is what makes ggml initialize its
        backend registry, and that is what prints the Vulkan banner to fd 2.
        """
        try:
            with quiet_native_stderr():
                import llama_cpp

                load = getattr(llama_cpp.llama_cpp._lib, "ggml_backend_load_all", None)
                if load is not None:
                    load()
                return bool(llama_cpp.llama_supports_gpu_offload())
        except Exception:
            return False

    def load(self, model_path: str, *, context_length: int, threads: int,
             gpu_layers: int, lora_path: str | None = None) -> None:
        with quiet_native_stderr():
            from llama_cpp import Llama  # lazy: only needed when actually loading

        # Never request offload a build cannot perform — it would silently run on
        # CPU while the plan believed otherwise.
        if gpu_layers and not self.supports_gpu_offload():
            raise RuntimeError("The selected GPU backend is unavailable.")

        kwargs: dict[str, Any] = dict(
            model_path=model_path,
            n_ctx=context_length,
            n_threads=threads,
            n_gpu_layers=gpu_layers,
            # One device, chosen deliberately. llama.cpp's default split mode
            # spreads layers across every visible device, which on a laptop with
            # both an iGPU and a discrete card produces a split nobody asked for
            # and a decode rate bounded by the slower half. The device itself was
            # already narrowed to one by the visible-devices pin.
            **({"split_mode": 0, "main_gpu": 0} if gpu_layers else {}),
            logits_all=False,
            verbose=False,
        )
        if lora_path:                       # task adapter
            kwargs["lora_path"] = lora_path
        with quiet_native_stderr():
            self._llm = Llama(**kwargs)
        self._lora_path = lora_path

    def unload(self) -> None:
        self._llm = None
        self._lora_path = None

    @property
    def active_adapter(self) -> str | None:
        return self._lora_path

    # ------------------------------------------------------------- metadata
    def metadata(self) -> ModelMetadata:
        llm = self._require()
        md: dict[str, str] = getattr(llm, "metadata", {}) or {}

        arch = md.get("general.architecture", "unknown")

        def mint(key_suffix: str, default: int = 0) -> int:
            # GGUF keys are architecture-prefixed, e.g. "qwen2.block_count".
            for k, v in md.items():
                if k == f"{arch}.{key_suffix}" or k.endswith("." + key_suffix):
                    try:
                        return int(v)
                    except (TypeError, ValueError):
                        return default
            return default

        n_layers = mint("block_count")
        n_heads = mint("attention.head_count")
        n_kv_heads = mint("attention.head_count_kv") or n_heads
        embedding_length = mint("embedding_length")
        context_ceiling = mint("context_length") or self.n_ctx
        head_dim = (embedding_length // n_heads) if n_heads else 0

        return ModelMetadata(
            name=md.get("general.name", "unknown"),
            architecture=arch,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            embedding_length=embedding_length,
            context_ceiling=context_ceiling,
            vocab_size=int(llm.n_vocab()),
            tokenizer_model=md.get("tokenizer.ggml.model", "unknown"),
            bos_token_id=_safe(llm.token_bos),
            eos_token_id=_safe(llm.token_eos),
        )

    # ------------------------------------------------------------- tokens
    def tokenize(self, text: str, *, add_bos: bool = False, special: bool = False) -> list[int]:
        return list(self._require().tokenize(
            text.encode("utf-8"), add_bos=add_bos, special=special))

    def special_token_ids(self, text: str) -> list[int]:
        """Token ids for `text` parsed WITH special tokens (e.g. '<|im_end|>').

        Used to derive stop-token ids so a chat end marker is caught by id and
        never emitted as text.
        """
        try:
            return list(self._require().tokenize(text.encode("utf-8"),
                                                 add_bos=False, special=True))
        except Exception:
            return []

    def detokenize_bytes(self, tokens: list[int]) -> bytes:
        return self._require().detokenize(tokens, special=True)

    def detokenize(self, tokens: list[int]) -> str:
        return self.detokenize_bytes(tokens).decode("utf-8", errors="replace")

    # ------------------------------------------------------------- exec
    def reset(self) -> None:
        self._require().reset()

    def eval(self, tokens: list[int]) -> None:
        if tokens:
            self._require().eval(list(tokens))

    def sample(self) -> int:
        # Sampling params are supplied per-call by the Gateway via a thin shim;
        # defaults here favour focused, low-variance output for an assistant.
        return int(self._require().sample(
            top_k=self._top_k, top_p=self._top_p, temp=self._temp,
            repeat_penalty=self._repeat_penalty))

    def accept(self, token: int) -> None:
        self._require().eval([token])

    def save_state(self) -> Any:
        return self._require().save_state()

    def load_state(self, state: Any) -> None:
        self._require().load_state(state)

    # ------------------------------------------------------------- props
    @property
    def eos_token_id(self) -> int | None:
        return _safe(self._require().token_eos)

    @property
    def n_ctx(self) -> int:
        return int(self._require().n_ctx())

    # Sampling knobs (set by the Gateway from task steering / config).
    _top_k = 40
    _top_p = 0.9
    _temp = 0.7
    _repeat_penalty = 1.1

    def configure_sampling(self, *, top_k: int, top_p: float, temp: float,
                           repeat_penalty: float) -> None:
        self._top_k, self._top_p, self._temp, self._repeat_penalty = (
            top_k, top_p, temp, repeat_penalty)

    def _require(self):
        if self._llm is None:
            raise RuntimeError("Backend has no model loaded; call load() first.")
        return self._llm


def _safe(fn) -> int | None:
    try:
        v = int(fn())
        return v if v >= 0 else None
    except Exception:
        return None
