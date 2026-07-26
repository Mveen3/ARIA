"""Inference engine — wires a Session Plan (Phase 3) to the Gateway (Phase 4).

This is the thin integration layer that makes the whole stack run end to end:
it resolves the model the Resource Manager selected *for this machine*, loads it
under the plan's context length / thread count / routing, and runs a chat turn
using the stable-prefix / volatile-suffix split that enables Prefix-KV reuse.

Prompt assembly here is deliberately minimal (a ChatML system/user split). The
Orchestrator (Phase 6) owns the real prompt construction — tool schemas,
retrieved context, task steering — but it will drive this exact Gateway.
"""

from __future__ import annotations

from collections.abc import Iterator

from resource_manager.models import SessionPlan

from .gateway import InferenceGateway
from .models import GenerationChunk, ModelMetadata
from .registry import ModelRegistry

# Qwen2.5 uses ChatML. The system block is the stable prefix (reused across
# turns); the user block + assistant-open is the volatile suffix.
_SYSTEM_TMPL = "<|im_start|>system\n{system}<|im_end|>\n"
_SUFFIX_TMPL = "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
_CHATML_STOP = ("<|im_end|>",)

DEFAULT_SYSTEM = (
    "You are ARIA, a helpful on-device assistant. Answer concisely and correctly."
)


class InferenceEngine:
    def __init__(self, plan: SessionPlan, registry: ModelRegistry | None = None):
        self._plan = plan
        self._registry = registry or ModelRegistry()
        self._gw = InferenceGateway(registry=self._registry)
        self._loaded = False

    def load(self) -> ModelMetadata:
        """Resolve (verify) the plan's tier model and load it under the plan."""
        model_path = self._registry.resolve(self._plan.generation.tier)
        meta = self._gw.load_model(
            model_path=model_path,
            context_length=self._plan.context.context_length,
            threads=self._plan.thread_count,
            gpu_layers=self._plan.routing.igpu_offload_layers,   # 0 on CPU path
            kv_cache_budget_bytes=self._plan.budget.kv_cache_bytes,
        )
        self._loaded = True
        if self._plan.features.speculative_decoding:
            self._enable_speculative()
        return meta

    def _enable_speculative(self, draft_tier: str = "XS") -> None:
        """Attach a draft model when the Session Plan enables speculation (§21).

        The plan only turns this on after Phase 8 measured a net gain here, so
        this is the point where that decision becomes real. Any problem (draft not
        provisioned, tokenizer mismatch) degrades silently to plain decoding —
        speculation is an optimization, never a requirement.
        """
        from .gguf_backend import GGUFBackend

        try:
            draft_path = self._registry.resolve(draft_tier)
        except Exception:
            return                       # draft not provisioned → plain decoding
        try:
            draft = GGUFBackend()
            draft.load(str(draft_path),
                       context_length=self._plan.context.context_length,
                       threads=self._plan.thread_count,
                       gpu_layers=self._plan.routing.igpu_offload_layers)
            self._gw.enable_speculative(draft)
            self._draft = draft
        except Exception:
            self._draft = None

    def chat_stream(
        self,
        user: str,
        *,
        system: str = DEFAULT_SYSTEM,
        max_tokens: int = 512,
    ) -> Iterator[GenerationChunk]:
        """Stream a single assistant turn. The system prompt is the cached prefix."""
        if not self._loaded:
            self.load()
        prefix = _SYSTEM_TMPL.format(system=system)
        suffix = _SUFFIX_TMPL.format(user=user)
        handle = self._gw.prefill(prefix)
        yield from self._gw.generate_stream(
            handle, suffix, max_tokens=max_tokens, stop=_CHATML_STOP)

    @property
    def gateway(self) -> InferenceGateway:
        return self._gw

    def close(self) -> None:
        if self._draft is not None:
            self._gw.disable_speculative()
            self._draft.unload()
            self._draft = None
        self._gw.unload_model()

    _draft = None
