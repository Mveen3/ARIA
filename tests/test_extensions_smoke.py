"""Phase 8 smoke tests — optional extensions and the self-tuning gate.

Model-free by design: the extensions are exercised through their pure functions
and a fake gateway, so the suite stays fast and CI-safe. What matters here is the
*governance* rule from the spec — an extension is enabled only when it clears its
Capability-Class gate AND won a measurement on this host (§21, §32).

Run:  python -m pytest tests/ -q
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from benchmark.models import ExtensionResult, TuningReport
from inference.models import ModelMetadata
from inference.speculative import (
    SpeculativeDecoder,
    TokenizerMismatchError,
    verify_tokenizer_compatibility,
)
from resource_manager.config import default_config
from resource_manager.features import FeatureInputs, resolve_features


# ------------------------------------------- tokenizer identity check (§21)
def _meta(**over) -> ModelMetadata:
    base = dict(name="m", architecture="qwen2", n_layers=36, n_heads=16, n_kv_heads=2,
                head_dim=128, embedding_length=2048, context_ceiling=32768,
                vocab_size=151936, tokenizer_model="gpt2", bos_token_id=1,
                eos_token_id=151645)
    base.update(over)
    return ModelMetadata(**base)


def test_compatible_draft_is_accepted():
    verify_tokenizer_compatibility(_meta(), _meta(n_layers=24))     # must not raise


@pytest.mark.parametrize("bad", [
    {"vocab_size": 32000},
    {"tokenizer_model": "llama"},
    {"eos_token_id": 2},
])
def test_incompatible_draft_is_refused(bad):
    """A draft with a different vocabulary would make verification meaningless."""
    with pytest.raises(TokenizerMismatchError):
        verify_tokenizer_compatibility(_meta(), _meta(**bad))


# ------------------------------------------------- speculative decode loop
class _FakeBackend:
    """Scripted backend: `sample()` walks a fixed token script."""

    def __init__(self, script):
        self.script = list(script)
        self.i = 0
        self.evaluated = []

    def sample(self):
        tok = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return tok

    def eval(self, tokens):
        self.evaluated.extend(tokens)

    def reset(self):
        self.i = 0
        self.evaluated.clear()


def test_speculative_accepts_matching_proposals():
    """When the draft agrees with the target, several tokens land per pass."""
    target = _FakeBackend([10, 11, 12, 13, 99])
    draft = _FakeBackend([10, 11, 12, 13])
    dec = SpeculativeDecoder(target, draft, lookahead=4)
    dec.sync_prompt([1, 2, 3])
    out = dec.step(None)
    # 4 proposals all matched, plus one token straight from the target.
    assert out == [10, 11, 12, 13, 99]
    assert dec.stats.proposed == 4 and dec.stats.accepted == 4


def test_speculative_rejects_on_divergence():
    """On the first mismatch the TARGET's token wins — output can't drift."""
    target = _FakeBackend([10, 55, 12, 13])     # disagrees at position 2
    draft = _FakeBackend([10, 11, 12, 13])
    dec = SpeculativeDecoder(target, draft, lookahead=4)
    dec.sync_prompt([1])
    out = dec.step(None)
    assert out == [10, 55]                       # target's choice replaces the draft's
    assert dec.stats.accepted == 1               # only the first proposal survived


# ------------------------------------------------------- retrieval helpers
def test_multihop_merge_dedupes_and_fuses():
    from retrieval.extensions import merge_multihop
    from retrieval.models import (
        Chunk,
        RetrievalResult,
        ScoredChunk,
        SourceMetadata,
        StageLatency,
    )

    def mk(cid, text):
        return ScoredChunk(
            chunk=Chunk(id=cid, text=text, source=SourceMetadata(path="p", kind="prose"),
                        doc_fingerprint="f", ordinal=0), score=1.0)

    def res(chunks):
        return RetrievalResult(query="q", query_type="factoid", strategy="dense",
                               chunks=tuple(chunks), latency=StageLatency(), reranked=False)

    a, b, c = mk("a", "A"), mk("b", "B"), mk("c", "C")
    merged = merge_multihop([res([a, b]), res([b, c])], k=3)
    ids = [sc.chunk.id for sc in merged]
    assert len(ids) == len(set(ids)) == 3        # de-duplicated
    assert ids[0] == "b"                          # appears in both → RRF favours it


# ---------------------------------------------------- the governance rule
GIB = 1024 ** 3


def _inputs(**over) -> FeatureInputs:
    """A capable machine by default; individual facts overridden per test."""
    base = dict(
        capability_class="C2", decode_tok_s=50.0,
        generation_budget_bytes=5 * GIB, encoder_budget_bytes=GIB,
        model_bytes=2 * GIB, draft_bytes=400 * 1024 * 1024,
        reranker_bytes=440 * 1024 * 1024, retrieval_available=True)
    base.update(over)
    return FeatureInputs(**base)


def test_capable_machine_enables_features_by_default():
    """No tuning report yet must not mean "everything off" — that was the bug."""
    feats = resolve_features(default_config(), _inputs())
    assert feats.hyde and feats.multi_hop and feats.reranking
    assert feats.speculative_decoding and feats.code_execution and feats.web_access


def test_measured_loss_turns_an_allowed_feature_off():
    """A measurement on this machine overrules the capability default."""
    feats = resolve_features(default_config(),
                             _inputs(measured={"hyde": False, "multi_hop": False}))
    assert feats.hyde is False and feats.multi_hop is False


def test_slow_generation_disables_the_extra_inference_pass():
    """HyDE and multi-hop cost a pass each; below a usable decode rate they hurt."""
    feats = resolve_features(default_config(), _inputs(decode_tok_s=6.0))
    assert feats.hyde is False and feats.multi_hop is False
    assert "over the" in feats.reasons["hyde"]


def test_reranking_needs_room_for_the_cross_encoder():
    feats = resolve_features(default_config(),
                             _inputs(encoder_budget_bytes=50 * 1024 * 1024))
    assert feats.reranking is False and "too small" in feats.reasons["reranking"]


def test_speculative_needs_both_models_resident():
    feats = resolve_features(default_config(),
                             _inputs(generation_budget_bytes=2 * GIB + 1))
    assert feats.speculative_decoding is False
    assert "does not fit" in feats.reasons["speculative_decoding"]


def test_every_verdict_carries_a_reason():
    """Status has to be able to answer "why is this off?" for every feature."""
    feats = resolve_features(default_config(), _inputs())
    for name in feats.as_dict():
        assert feats.reasons.get(name), f"no reason recorded for {name}"


# ------------------------------------------------------------- report model
def test_tuning_report_roundtrip_and_decisions():
    r = TuningReport(
        schema_version="tuning.v1", generated_at="t", profile_fingerprint="fp",
        capability_class="C0", tier="M",
        results=(
            ExtensionResult("hyde", "ms", 10.0, 20.0, 100.0, False, "too slow here"),
            ExtensionResult("speculative_decoding", "tok/s", 10.0, 13.0, 30.0, True, "won"),
        ))
    back = TuningReport.from_dict(r.to_dict())
    assert back.decisions() == {"hyde": False, "speculative_decoding": True}



# ------------------------------- regressions found in the final audit --------
def test_speculative_state_is_per_instance():
    """A mutable class attribute would leak history between decoders."""
    a = SpeculativeDecoder(_FakeBackend([1]), _FakeBackend([1]))
    b = SpeculativeDecoder(_FakeBackend([2]), _FakeBackend([2]))
    a.sync_prompt([10, 11])
    assert b._history == []          # b must not see a's history
    assert a._history == [10, 11]


def test_orchestrator_refuses_stale_result():
    """An unfinished turn must not surface the previous turn's answer."""
    from orchestration.orchestrator import Orchestrator

    orch = Orchestrator.__new__(Orchestrator)      # no model needed
    orch._last_result = None
    with pytest.raises(RuntimeError):
        _ = orch.last_result


def test_retriever_accepts_extension_gates():
    """HyDE / multi-hop must be constructor-settable so the plan can drive them."""
    import inspect

    from retrieval.retriever import Retriever

    params = inspect.signature(Retriever.__init__).parameters
    assert {"hyde_enabled", "multi_hop_enabled", "gateway"} <= set(params)


def test_engine_wires_speculative_from_the_plan():
    """The plan's speculative gate must actually reach the Gateway."""
    import inspect

    from inference.engine import InferenceEngine

    src = inspect.getsource(InferenceEngine.load)
    assert "speculative_decoding" in src and "_enable_speculative" in src

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
