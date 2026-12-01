"""Inference smoke tests — subsystem contracts and invariants.

Split into two groups:

  * Model-independent (always run): manifest integrity, the Model Registry's
    verification/refusal behaviour, and the Prefix-KV cache — none of
    which need the multi-GB model file, so they pass on CI.
  * Model-dependent (skipped if the GGUF isn't provisioned): a real load +
    metadata read + short generation + prefix-cache reuse.

Run:  python -m pytest tests/ -q
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from inference.manifest import GENERATION_MODELS, entry_for_tier
from inference.prefix_kv import PrefixKVCache
from inference.registry import (
    IntegrityError,
    ModelRegistry,
    NotProvisionedError,
)


# ---------------------------------------------------------------- manifest
def test_manifest_hashes_are_valid_sha256():
    assert set(GENERATION_MODELS) == {"XS", "S", "M", "L", "XL"}
    for entry in GENERATION_MODELS.values():
        assert len(entry.sha256) == 64
        int(entry.sha256, 16)                 # valid hex
        assert entry.url.startswith("https://huggingface.co/")
        assert entry.filename.endswith(".gguf")


# ---------------------------------------------------------------- registry
def test_registry_refuses_unprovisioned(tmp_path):
    reg = ModelRegistry(models_dir=tmp_path)
    assert reg.is_provisioned("M") is False
    with pytest.raises(NotProvisionedError):
        reg.resolve("M")


def test_registry_rejects_bad_hash(tmp_path):
    """A file present but not matching its pinned hash must never load."""
    reg = ModelRegistry(models_dir=tmp_path)
    entry = entry_for_tier("XS")
    # Write a decoy file with the right *name* but wrong *content*.
    (tmp_path / entry.filename).write_bytes(b"not a real gguf")
    assert reg.is_provisioned("XS") is False
    with pytest.raises(IntegrityError):
        reg.resolve("XS")



def test_prefix_cache_hit_and_miss():
    cache = PrefixKVCache(capacity_bytes=10_000)
    key = PrefixKVCache.key_for("system prompt")
    assert cache.get(key) is None and cache.misses == 1
    cache.put(key, n_tokens=5, state=object(), approx_bytes=1000)
    assert cache.get(key) is not None and cache.hits == 1


def test_prefix_cache_lru_eviction_by_budget():
    cache = PrefixKVCache(capacity_bytes=2500)
    for i in range(4):                          # 4 × 1000 bytes into a 2500 budget
        cache.put(f"k{i}", n_tokens=1, state=object(), approx_bytes=1000)
    assert cache.resident_bytes <= 2500
    assert cache.count <= 2                      # only the 2 most-recent survive


def test_prefix_cache_evict_all():
    cache = PrefixKVCache(capacity_bytes=10_000)
    cache.put("k", 1, object(), 1000)
    cache.evict_all()
    assert cache.count == 0 and cache.resident_bytes == 0


# ---------------------------------------------------------------- recalibrate
def test_apply_measurement_replaces_estimate():
    """A real measurement replaces only the measured tier's estimate."""
    from calibration import calibrate_host
    from inference.models import GenerationStats
    from inference.recalibrate import apply_measurement

    record = calibrate_host(run_sustained_load=False, use_cache=False)
    stats = GenerationStats(
        prompt_tokens=40, generated_tokens=64, prefill_seconds=1.0, decode_seconds=6.4,
        prefill_tok_s=40.0, decode_tok_s=10.0, prefix_cache_hit=False,
        context_length=2048, threads=4)
    updated = apply_measurement(record, "M", stats)
    m = next(t for t in updated.tier_estimates if t.tier == "M")
    assert m.measured is True and m.est_decode_tok_s == 10.0 and m.method.startswith("measured")
    xs = next(t for t in updated.tier_estimates if t.tier == "XS")
    assert xs.measured is False           # other tiers keep their roofline estimate


# ---------------------------------------------- model-dependent (skip if absent)
# Run the real checks with an installed model even on an XS-only laptop.
_TEST_TIER = next((tier for tier in GENERATION_MODELS if ModelRegistry().is_provisioned(tier)), None)


@pytest.mark.skipif(_TEST_TIER is None, reason="no generation model provisioned")
def test_real_load_metadata_and_generate():
    from inference.engine import InferenceEngine
    from inference.models import BoundaryType
    from resource_manager.planner import plan_session

    plan = plan_session(max_tier=_TEST_TIER)
    engine = InferenceEngine(plan)
    meta = engine.load()
    # Real metadata read from the GGUF (replaces planning's estimates).
    assert meta.n_layers > 0 and meta.n_kv_heads > 0 and meta.context_ceiling > 0

    chunks = list(engine.chat_stream("Say the word 'ok'.", max_tokens=16))
    assert any(c.type == BoundaryType.TOKEN for c in chunks)
    assert chunks[-1].type in (BoundaryType.FINAL_ANSWER, BoundaryType.TOOL_CALL)
    engine.close()


def test_prefix_cache_is_off_on_a_gpu_and_on_for_cpu_inference():
    """The Prefix-KV cache is a CPU optimization and a GPU liability.

    On a 4 GiB discrete GPU, restoring a cached 1139-token prefix costs 523 ms against
    486 ms to recompute it, and each save allocates a context-sized buffer
    (302 MiB at 8192 tokens) plus two copies — ten turns take resident memory
    from 1.1 to 6.2 GiB. With the cache off, the same ten hold flat at 2.2 GiB.
    """
    from inference.engine import InferenceEngine
    from resource_manager.planner import plan_session

    plan = plan_session()
    budget = plan.budget.kv_cache_bytes
    assert budget > 0, "the plan should still compute a KV budget"

    engine = InferenceEngine(plan)
    if plan.routing.device_kind == "cpu":
        assert engine._prefix_cache_budget() == budget
    else:
        assert engine._prefix_cache_budget() == 0

    # And the routing decision is the only thing that changes it.
    object.__setattr__(plan.routing, "device_kind", "cpu")
    assert InferenceEngine(plan)._prefix_cache_budget() == budget
    object.__setattr__(plan.routing, "device_kind", "gpu")
    assert InferenceEngine(plan)._prefix_cache_budget() == 0


@pytest.mark.skipif(_TEST_TIER is None, reason="no generation model provisioned")
def test_repeated_turns_do_not_grow_resident_memory():
    """Resident memory must not grow without bound across turns.

    Five short turns are enough: a per-turn leak of the kind this guards against
    ran at roughly 400 MiB, so it blows past this budget immediately, while
    normal allocator noise stays well inside it.
    """
    import psutil

    from inference.engine import InferenceEngine
    from resource_manager.planner import plan_session

    engine = InferenceEngine(plan_session(max_tier=_TEST_TIER))
    engine.load()
    proc = psutil.Process()
    try:
        list(engine.chat_stream("Say ok.", max_tokens=8))     # warm up
        before = proc.memory_info().rss
        for i in range(5):
            list(engine.chat_stream(f"Say the number {i}.", max_tokens=8))
        grew = (proc.memory_info().rss - before) / 2**20
    finally:
        engine.close()
    assert grew < 400, f"resident memory grew {grew:.0f} MiB over five turns"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_disabled_cache_skips_snapshot_and_stream_handles_split_markers():
    from types import SimpleNamespace
    from inference.gateway import InferenceGateway
    from inference.models import BoundaryType

    class Backend:
        eos_token_id = 0

        def load(self, *args, **kwargs):
            pass

        def metadata(self):
            return SimpleNamespace(n_layers=2, n_kv_heads=1, head_dim=32)

        def reset(self):
            self.tokens = iter([1, 2, 3, 4, 5])

        def tokenize(self, text, **kwargs):
            return [10]

        def eval(self, tokens):
            pass

        def sample(self):
            return next(self.tokens)

        def accept(self, token):
            pass

        def detokenize_bytes(self, tokens):
            return [b"", b"caf", b"\xc3", b"\xa9", b"</tool_", b"call>"][tokens[0]]

        def save_state(self):
            pytest.fail("snapshot allocated with cache disabled")

    gateway = InferenceGateway(backend=Backend())
    gateway.load_model(model_path="test", context_length=64, threads=1, gpu_layers=0,
                       kv_cache_budget_bytes=0)
    handle = gateway.prefill("sys")
    chunks = list(gateway.generate_stream(handle, "question", stop=("</tool_call>",)))
    assert "".join(c.text for c in chunks if c.type == BoundaryType.TOKEN) == "café"
    assert chunks[-1].payload == "café"
