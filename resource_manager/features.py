"""Which optional features run — decided from what the machine can actually do.

The previous rule was a table of class letters: HyDE needed C2, multi-hop needed
C3, reranking needed C1. On a laptop that classified as C0 (see
:mod:`profiler.classify` for why that was itself wrong) the answer was "no" to
everything, permanently, and nothing in the answer referred to the resource the
feature actually consumes.

Features are resolved here from the concrete facts each one depends on:

    reranking             encoder budget ≥ the cross-encoder, and one is pinned
    speculative decoding  draft + target both fit the generation budget
    HyDE / multi-hop      decode fast enough that an extra pass stays interactive
    code execution        always available; the safety layer, not a class letter,
                          is what keeps it from doing damage
    task adapters         an adapter is manifested for this model (none yet)
    web access            on — the assistant may search and read public pages

Each decision carries the reason it was made, so ``aria status`` can explain
"off because …" instead of leaving the user to guess. Measurements from the
self-tuning stage override the defaults in either direction: a feature that
loses on this hardware is switched off even though it was allowed, and one that
wins is kept on. Defaults enable; measurement corrects.
"""

from __future__ import annotations

from dataclasses import dataclass

from calibration.slo import class_rank

from .config import ResourceConfig
from .models import FeatureGates

GIB = 1024 ** 3

# An extra inference pass per query is only acceptable if it stays under about
# two and a half seconds, which is where an interactive turn starts to feel
# broken. Both query-expansion features spend roughly 64 tokens.
_EXPANSION_TOKENS = 64
_EXPANSION_BUDGET_S = 2.5

# Headroom over the raw file size for a resident encoder (runtime buffers).
_ENCODER_OVERHEAD = 1.4


@dataclass(frozen=True)
class FeatureInputs:
    """Everything the resolver needs, gathered once by the caller."""

    capability_class: str
    decode_tok_s: float | None            # measured where available
    generation_budget_bytes: int
    encoder_budget_bytes: int
    model_bytes: int                      # the selected generation model
    draft_bytes: int = 0                  # the speculative draft model, 0 if none
    reranker_bytes: int = 0               # the pinned cross-encoder, 0 if none
    has_adapter: bool = False
    retrieval_available: bool = True
    measured: dict[str, bool] | None = None      # self-tuning verdicts


def _expansion_affordable(decode_tok_s: float | None) -> tuple[bool, str]:
    if not decode_tok_s:
        return False, "generation speed has not been measured yet"
    cost = _EXPANSION_TOKENS / decode_tok_s
    if cost <= _EXPANSION_BUDGET_S:
        return True, f"an extra {_EXPANSION_TOKENS}-token pass costs ~{cost:.1f}s at {decode_tok_s:.0f} tok/s"
    return False, (f"an extra pass would cost ~{cost:.1f}s at {decode_tok_s:.0f} tok/s, "
                   f"over the {_EXPANSION_BUDGET_S:.1f}s interactive budget")


def resolve_features(
    config: ResourceConfig,
    inputs: FeatureInputs,
) -> FeatureGates:
    """Resolve every optional feature, with a reason for each verdict."""
    measured = inputs.measured or {}
    reasons: dict[str, str] = {}

    def decide(name: str, allowed: bool, reason: str, *, gate: str = "") -> bool:
        """Apply the default, then let a measurement overrule it.

        ``gate`` is the name the self-tuner records its verdict under, when that
        differs from the field name the plan exposes.
        """
        key = gate or name
        if key in measured and allowed:
            # Allowed by capability, but the tuner ran it here: trust the tuner.
            if not measured[key]:
                reasons[name] = f"measured on this machine and it did not help ({reason})"
                return False
            reasons[name] = f"measured faster on this machine ({reason})"
            return True
        reasons[name] = reason
        return allowed

    # --- reranking: bounded by the encoder budget, not by speed --------------
    if inputs.reranker_bytes <= 0:
        rerank_ok, rerank_why = False, "no cross-encoder is pinned in the model manifest"
    elif not inputs.retrieval_available:
        rerank_ok, rerank_why = False, "there is no index to rerank"
    else:
        need = int(inputs.reranker_bytes * _ENCODER_OVERHEAD)
        rerank_ok = need <= inputs.encoder_budget_bytes
        rerank_why = (
            f"the cross-encoder needs ~{need / GIB:.2f} GiB and the encoder budget is "
            f"{inputs.encoder_budget_bytes / GIB:.2f} GiB"
            + ("" if rerank_ok else " — too small"))

    # --- speculative decoding: both models must be resident at once ----------
    if inputs.draft_bytes <= 0:
        spec_ok, spec_why = False, "no draft model is available for this family"
    else:
        need = int((inputs.model_bytes + inputs.draft_bytes) * config.safety_factor)
        spec_ok = need <= inputs.generation_budget_bytes
        spec_why = (
            f"draft + target need ~{need / GIB:.2f} GiB of the "
            f"{inputs.generation_budget_bytes / GIB:.2f} GiB generation budget"
            + ("" if spec_ok else " — does not fit"))

    # --- query expansion: bounded by decode speed ----------------------------
    expansion_ok, expansion_why = _expansion_affordable(inputs.decode_tok_s)
    if not inputs.retrieval_available:
        expansion_ok, expansion_why = False, "there is no index to retrieve from"

    return FeatureGates(
        reranking=decide("reranking", rerank_ok, rerank_why),
        speculative_decoding=decide("speculative_decoding", spec_ok, spec_why),
        adapters=decide(
            "adapters", inputs.has_adapter,
            "a task adapter is manifested for this model" if inputs.has_adapter
            else "no LoRA task adapter is manifested for this model",
            gate="task_adapters"),
        hyde=decide("hyde", expansion_ok, expansion_why),
        multi_hop=decide("multi_hop", expansion_ok, expansion_why),
        code_execution=decide(
            "code_execution", config.allow_code_execution,
            "enabled; every side effect passes the safety review first"
            if config.allow_code_execution else "disabled in configuration"),
        web_access=decide(
            "web_access", config.allow_web_access,
            "enabled; the assistant may search the web and read public pages"
            if config.allow_web_access else "disabled in configuration"),
        reasons=reasons,
    )


def class_allows(min_class: str, current: str) -> bool:
    """Retained for the few places that still express a hard class floor."""
    rank = class_rank(current)
    return rank >= 0 and rank >= class_rank(min_class)
