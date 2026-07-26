"""Phase 4 smoke tests — Inference Subsystem contracts & invariants.

Split into two groups:

  * Model-independent (always run): manifest integrity, the Model Registry's
    verification/refusal behaviour (§20), and the Prefix-KV cache (§18) — none of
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
    """A file present but not matching its pinned hash must never load (§20)."""
    reg = ModelRegistry(models_dir=tmp_path)
    entry = entry_for_tier("XS")
    # Write a decoy file with the right *name* but wrong *content*.
    (tmp_path / entry.filename).write_bytes(b"not a real gguf")
    assert reg.is_provisioned("XS") is False
    with pytest.raises(IntegrityError):
        reg.resolve("XS")


def test_registry_airgap_blocks_download(tmp_path):
    reg = ModelRegistry(models_dir=tmp_path, airgap=True)
    with pytest.raises(NotProvisionedError):
        reg.provision("M")


# ---------------------------------------------------------------- prefix-KV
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
    """A real measurement replaces only the measured tier's estimate (§10 on-demand)."""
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
def _model_available() -> bool:
    return ModelRegistry().is_provisioned("M")


@pytest.mark.skipif(not _model_available(), reason="M-tier model not provisioned")
def test_real_load_metadata_and_generate():
    from resource_manager.planner import plan_session
    from inference.engine import InferenceEngine
    from inference.models import BoundaryType

    plan = plan_session()
    engine = InferenceEngine(plan)
    meta = engine.load()
    # Real metadata read from the GGUF (replaces Phase 3's estimates).
    assert meta.n_layers > 0 and meta.n_kv_heads > 0 and meta.context_ceiling > 0

    chunks = list(engine.chat_stream("Say the word 'ok'.", max_tokens=16))
    assert any(c.type == BoundaryType.TOKEN for c in chunks)
    assert chunks[-1].type in (BoundaryType.FINAL_ANSWER, BoundaryType.TOOL_CALL)
    engine.close()


@pytest.mark.skipif(not _model_available(), reason="M-tier model not provisioned")
def test_prefix_cache_reused_across_turns():
    from resource_manager.planner import plan_session
    from inference.engine import InferenceEngine

    plan = plan_session()
    engine = InferenceEngine(plan)
    engine.load()
    # First turn: prefix (system) is a cache miss; second turn: a hit.
    list(engine.chat_stream("Hi.", max_tokens=4))
    first = engine.gateway.last_stats.prefix_cache_hit
    list(engine.chat_stream("Hello again.", max_tokens=4))
    second = engine.gateway.last_stats.prefix_cache_hit
    assert first is False and second is True
    engine.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
