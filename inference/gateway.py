"""Inference Gateway.

The single interface the rest of the system uses for inference, identical
regardless of which backend is active. It composes the mandatory
GGUF backend, the Prefix-KV cache, and streaming with boundary signals into one
set of operations:

    load_model(plan) / unload_model()
    model_metadata()
    tokenize(text) / detokenize(tokens)
    prefill(prefix) -> PrefixHandle           (creates or reuses a KV cache entry)
    generate_stream(handle, suffix) -> chunks  (tokens + boundary signals)
    apply_adapter(id) / clear_adapter()        (no-op where adapters are disabled)
    cancel()

All routing, offload, thread count, and context length are supplied by the
Session Plan; the Gateway does not decide policy.
"""

from __future__ import annotations

import codecs
import time
from collections.abc import Iterator
from pathlib import Path

from .backend_base import Backend
from .gguf_backend import GGUFBackend
from .models import (
    BoundaryType,
    GenerationChunk,
    GenerationStats,
    ModelMetadata,
    PrefixHandle,
)
from .prefix_kv import PrefixKVCache
from .registry import ModelRegistry

# Tokens kept free for the reply when a prompt has to be clipped to fit.
_RESERVE_FOR_REPLY = 256


class ContextOverflowError(RuntimeError):
    """The prompt does not fit the context window.

    Raised instead of letting llama.cpp fail the batch. Its failure mode is not
    an exception you can recover from: the decode returns an error and the
    context is left in a state where the next call can abort the process.
    """


class InferenceGateway:
    def __init__(self, backend: Backend | None = None, registry: ModelRegistry | None = None):
        self._backend = backend or GGUFBackend()
        self._registry = registry or ModelRegistry()
        self._cache: PrefixKVCache | None = None
        self._meta: ModelMetadata | None = None
        self._cancel = False
        self._threads = 1
        self._context_length = 0
        self._kv_bytes_per_token = 0
        self.last_stats: GenerationStats | None = None
        # Optional extension state.
        self._speculative = None
        self._active_adapter: str | None = None
        self._loaded_args: dict | None = None
        self._last_prefix_tokens: list[int] = []

    # --------------------------------------------------------------- lifecycle
    def load_model(self, *, model_path: str | Path, context_length: int, threads: int,
                   gpu_layers: int, kv_cache_budget_bytes: int) -> ModelMetadata:
        """Load a model per the Session Plan and size the Prefix-KV cache to the
        plan's KV budget."""
        self._backend.load(str(model_path), context_length=context_length,
                           threads=threads, gpu_layers=gpu_layers)
        self._context_length = context_length
        self._threads = threads
        # Remembered so an adapter swap can reload with identical settings.
        self._loaded_args = {"model_path": str(model_path), "context_length": context_length,
                             "threads": threads, "gpu_layers": gpu_layers}
        self._meta = self._backend.metadata()
        # Real KV bytes/token from actual metadata (2 = fp16 K and V element).
        m = self._meta
        self._kv_bytes_per_token = 2 * m.n_layers * m.n_kv_heads * m.head_dim * 2
        self._cache = PrefixKVCache(kv_cache_budget_bytes) if kv_cache_budget_bytes > 0 else None
        return m

    def unload_model(self) -> None:
        self._backend.unload()
        self._cache = None
        self._meta = None

    @property
    def backend(self) -> Backend:
        """The loaded backend, for callers that need to tokenize against it."""
        return self._backend

    @property
    def context_length(self) -> int:
        return self._context_length

    def model_metadata(self) -> ModelMetadata:
        return self._require_meta()

    # --------------------------------------------------------------- tokens
    def tokenize(self, text: str, *, add_bos: bool = False) -> list[int]:
        return self._backend.tokenize(text, add_bos=add_bos)

    def detokenize(self, tokens: list[int]) -> str:
        return self._backend.detokenize(tokens)

    # --------------------------------------------------------------- prefill
    def prefill(self, prefix_text: str) -> PrefixHandle:
        """Build or reuse the KV state for a stable prefix.

        On a cache hit the transformer is NOT re-run over the prefix — the saved
        KV state is restored (a memcpy). On a miss the prefix is evaluated once
        and snapshotted.
        """
        self._require_meta()
        cache = self._cache
        key = PrefixKVCache.key_for(prefix_text)

        entry = cache.get(key) if cache else None
        if entry is not None:
            self._backend.load_state(entry.state)
            self._last_prefill_seconds = 0.0
            self._last_prefill_tokens = entry.n_tokens
            # A cache hit restores KV without re-tokenizing; keep the token list
            # so a draft model can still be synced to the same prompt.
            self._last_prefix_tokens = self._backend.tokenize(
                prefix_text, add_bos=True, special=True)
            return PrefixHandle(key=key, n_tokens=entry.n_tokens, cache_hit=True)

        # Miss: evaluate the prefix fresh and snapshot it.
        self._backend.reset()
        tokens = self._backend.tokenize(prefix_text, add_bos=True, special=True)
        if self._context_length and len(tokens) >= self._context_length:
            raise ContextOverflowError("The system prompt exceeds the planned context window.")
        self._last_prefix_tokens = tokens
        t0 = time.perf_counter()
        self._backend.eval(tokens)
        self._last_prefill_seconds = time.perf_counter() - t0
        self._last_prefill_tokens = len(tokens)
        if cache is not None:
            approx = self._kv_bytes_per_token * len(tokens)
            if approx <= cache.capacity_bytes:
                state = self._backend.save_state()
                size = getattr(state, "llama_state_size", 0)
                size += getattr(getattr(state, "scores", None), "nbytes", 0)
                size += getattr(getattr(state, "input_ids", None), "nbytes", 0)
                size = max(approx, size)
                cache.put(key, len(tokens), state, size)
        return PrefixHandle(key=key, n_tokens=len(tokens), cache_hit=False)

    # --------------------------------------------------------------- generate
    def generate_stream(
        self,
        handle: PrefixHandle,
        suffix_text: str,
        *,
        max_tokens: int = 512,
        stop: tuple[str, ...] = (),
        tool_call_marker: str | None = None,
    ) -> Iterator[GenerationChunk]:
        """Continue from a prefilled prefix, streaming tokens and boundary signals.

        Yields ``GenerationChunk``s: TOKEN for each piece of text, then exactly one
        terminal boundary — FINAL_ANSWER (EOS/stop), TOOL_CALL (marker seen), or
        CANCELLED. ``self.last_stats`` is set when the stream ends.
        """
        self._require_meta()
        self._cancel = False
        backend = self._backend
        eos = backend.eos_token_id

        # Stop-token IDs: EOS plus any single-token special markers among `stop`
        # (e.g. "<|im_end|>"). Breaking by id means the marker is never emitted.
        stop_ids: set[int] = set()
        if eos is not None:
            stop_ids.add(eos)
        get_special = getattr(backend, "special_token_ids", None)
        if get_special is not None:
            for s in stop:
                ids = get_special(s)
                if len(ids) == 1:
                    stop_ids.add(ids[0])

        # Prompt-process the volatile suffix (counts toward prefill/TTFT).
        suffix_tokens = backend.tokenize(suffix_text, add_bos=False, special=True)

        # Refuse a prompt the window cannot hold, rather than handing it to
        # llama.cpp. Over-long batches do not fail gracefully there: the decode
        # errors out ("failed to find a memory slot for batch of size 152"), and
        # continuing to use the context afterwards has taken the process down
        # with a segfault. Callers keep the prompt inside the window; this is the
        # backstop that turns a crash into a clear message.
        room = self._context_length - self._last_prefill_tokens
        if self._context_length and len(suffix_tokens) >= room:
            keep = max(0, room - _RESERVE_FOR_REPLY)
            if keep <= 0:
                raise ContextOverflowError(
                    f"The prompt needs {len(suffix_tokens) + self._last_prefill_tokens} "
                    f"tokens but the context window is {self._context_length}. "
                    "Start a new conversation, or re-run setup to plan a larger "
                    "window.")
            # Keep the tail: the user's question and the most recent tool output
            # matter more than the oldest turn.
            suffix_tokens = suffix_tokens[-keep:]

        t_pref = time.perf_counter()
        try:
            backend.eval(suffix_tokens)
        except Exception as exc:
            backend.reset()
            self._last_prefix_tokens = []
            raise ContextOverflowError(
                f"The model could not process this prompt ({exc}). The "
                "conversation has been reset; ask again.") from exc
        prefill_seconds = self._last_prefill_seconds + (time.perf_counter() - t_pref)
        prompt_tokens = self._last_prefill_tokens + len(suffix_tokens)

        full = ""            # all decoded text
        emitted = 0          # chars already yielded as TOKEN chunks
        generated = 0
        used_ctx = prompt_tokens
        terminal = BoundaryType.FINAL_ANSWER
        t_dec = time.perf_counter()

        # Stop / tool markers are matched against the accumulated text; the marker
        # itself is never emitted (we only ever yield text *before* it), so a
        # special token like "<|im_end|>" cannot leak into the answer.
        markers = tuple(stop) + ((tool_call_marker,) if tool_call_marker else ())

        # Speculative decoding proposes several tokens per target pass; it
        # is used only when a draft model was attached AND measured beneficial.
        # The draft must start from the SAME prompt as the target, so we replay
        # prefix+suffix into it (the draft is small, so this is cheap).
        spec = self._speculative
        if spec is not None:
            try:
                spec.sync_prompt(self._last_prefix_tokens + suffix_tokens)
            except Exception:
                spec = None                      # any draft problem → plain decode

        pending: list[int] = []      # verified-but-not-yet-emitted tokens
        last_token: int | None = None
        cut = -1
        token_bytes = getattr(backend, "detokenize_bytes", None)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        marker_prefixes = {m[:n] for m in markers for n in range(1, len(m))}
        longest = max(map(len, markers), default=0)

        while generated < max_tokens:
            if self._cancel:
                terminal = BoundaryType.CANCELLED
                break

            if not pending:
                try:
                    if spec is not None and used_ctx + spec.lookahead + 1 >= self._context_length:
                        spec = None
                    if spec is not None:
                        try:
                            pending = spec.step(last_token)
                        except Exception:
                            spec = None                  # fall back to plain decode
                            pending = [backend.sample()]
                    else:
                        pending = [backend.sample()]
                except Exception:
                    # A sampling or decode failure mid-stream leaves the context
                    # unusable. End the turn with whatever was produced and reset,
                    # so the next question starts from a clean state instead of
                    # crashing the process.
                    backend.reset()
                    self._last_prefix_tokens = []
                    terminal = BoundaryType.FINAL_ANSWER
                    break

            token = pending.pop(0)
            last_token = token
            if token in stop_ids:
                break                                    # FINAL_ANSWER (default)
            full += decoder.decode(token_bytes([token])) if token_bytes else backend.detokenize([token])
            generated += 1
            used_ctx += 1

            # Find the earliest marker, if any; visible text ends there.
            cut = min((pos for m in markers if (pos := full.find(m, emitted)) >= 0), default=-1)
            end = len(full) if cut < 0 else cut
            if cut < 0:
                # A marker can span tokens. Hold only its undecided tail.
                for size in range(min(longest - 1, len(full)), 0, -1):
                    if full[-size:] in marker_prefixes:
                        end -= size
                        break
            visible = full[:end]
            if len(visible) > emitted:
                yield GenerationChunk(BoundaryType.TOKEN, text=visible[emitted:], token_id=token)
                emitted = len(visible)

            if cut != -1:
                terminal = (BoundaryType.TOOL_CALL
                            if tool_call_marker and full.find(tool_call_marker) == cut
                            else BoundaryType.FINAL_ANSWER)
                break
            if used_ctx >= self._context_length - 1:
                break

            # Under speculation the target already advanced during verification;
            # only the plain path needs to feed the token back.
            if spec is None:
                backend.accept(token)

        if cut < 0 and terminal != BoundaryType.CANCELLED:
            full += decoder.decode(b"", final=True)
            if emitted < len(full):
                yield GenerationChunk(BoundaryType.TOKEN, text=full[emitted:])
                emitted = len(full)
        decode_seconds = time.perf_counter() - t_dec
        self.last_stats = GenerationStats(
            prompt_tokens=prompt_tokens,
            generated_tokens=generated,
            prefill_seconds=round(prefill_seconds, 4),
            decode_seconds=round(decode_seconds, 4),
            prefill_tok_s=round(prompt_tokens / prefill_seconds, 1) if prefill_seconds > 0 else None,
            decode_tok_s=round(generated / decode_seconds, 1) if decode_seconds > 0 else None,
            prefix_cache_hit=handle.cache_hit,
            context_length=self._context_length,
            threads=self._threads,
        )
        yield GenerationChunk(terminal, payload=full[:emitted])

    # --------------------------------------------------------------- misc
    def cancel(self) -> None:
        self._cancel = True

    # ----------------------------------------------- optional extensions
    def apply_adapter(self, adapter_path: str | None) -> None:
        """Apply a task adapter (LoRA)

        llama.cpp binds a LoRA at model-load time, so switching adapters means a
        reload. That is why adapters are gated to higher classes: on a machine
        where loading takes seconds, hot-swapping per turn is not free. Calling
        with ``None`` clears the adapter.
        """
        if self._loaded_args is None:
            raise RuntimeError("No model loaded; call load_model() first.")
        if adapter_path == self._active_adapter:
            return
        args = dict(self._loaded_args)
        self._backend.unload()
        self._backend.load(args["model_path"], context_length=args["context_length"],
                           threads=args["threads"], gpu_layers=args["gpu_layers"],
                           lora_path=adapter_path)
        self._meta = self._backend.metadata()
        self._active_adapter = adapter_path
        if self._cache:
            self._cache.evict_all()      # KV from the previous weights is invalid

    def clear_adapter(self) -> None:
        self.apply_adapter(None)

    @property
    def active_adapter(self) -> str | None:
        return self._active_adapter

    def enable_speculative(self, draft_backend, *, lookahead: int = 4) -> None:
        """Attach a draft model for speculative decoding.

        Refuses a draft whose tokenizer/vocabulary differs from the target — a
        mismatch would make verification meaningless (and the output wrong).
        """
        from .speculative import SpeculativeDecoder, verify_tokenizer_compatibility

        verify_tokenizer_compatibility(self._require_meta(), draft_backend.metadata())
        self._speculative = SpeculativeDecoder(self._backend, draft_backend,
                                               lookahead=lookahead)

    def disable_speculative(self) -> None:
        self._speculative = None

    @property
    def speculative_stats(self):
        return self._speculative.stats if self._speculative else None

    def configure_sampling(self, *, top_k: int = 40, top_p: float = 0.9,
                           temp: float = 0.7, repeat_penalty: float = 1.1) -> None:
        if isinstance(self._backend, GGUFBackend):
            self._backend.configure_sampling(
                top_k=top_k, top_p=top_p, temp=temp, repeat_penalty=repeat_penalty)

    @property
    def prefix_cache(self) -> PrefixKVCache | None:
        return self._cache

    # --------------------------------------------------------------- internals
    _last_prefill_seconds = 0.0
    _last_prefill_tokens = 0

    def _require_meta(self) -> ModelMetadata:
        if self._meta is None:
            raise RuntimeError("No model loaded; call load_model() first.")
        return self._meta
