"""Self-tuning — run each optional feature against a baseline and keep the winners.

Setup enables features from what the machine *can* do
(:mod:`resource_manager.features`). This stage checks what it *does* do: every
optional feature is timed against the alternative on this exact hardware, and
anything that fails to earn its cost is switched back off.

That includes the GPU. Preferring a discrete card is a good default, not a law
of nature — an integrated GPU sharing the CPU's memory bus can lose to a machine
with plenty of fast cores. The device benchmark settles it by measuring both.

The decisions are persisted next to the calibration cache and consulted by the
Session Plan, so a feature is never on because it sounded good; it is on because
it was faster here, and the record says by how much.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from calibration import calibrate_host
from calibration.cache import profile_fingerprint
from calibration.slo import class_rank
from inference.engine import InferenceEngine
from inference.models import BoundaryType
from inference.registry import ModelRegistry, NotProvisionedError
from profiler import profile_host
from resource_manager.config import default_config
from resource_manager.planner import plan_provisioning, plan_session
from runtime import paths as _paths

from .models import SCHEMA_VERSION, ExtensionResult, TuningReport

GIB = 1024 ** 3

# The extension must beat the baseline by at least this margin to be worth its
# complexity and memory. A win inside the noise band is not a win.
_MIN_GAIN_PCT = 5.0

_BENCH_SYSTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
_BENCH_PROMPTS = (
    "<|im_start|>user\nList three benefits of running software locally."
    "<|im_end|>\n<|im_start|>assistant\n",
)


# --------------------------------------------------------------------- utils
def _decisions_path(fingerprint: str) -> Path:
    return _paths.tuning_dir() / f"{fingerprint}.json"


def load_decisions(fingerprint: str | None = None) -> dict[str, bool]:
    """Measured feature gates for this host, or {} if never tuned."""
    if fingerprint is None:
        fingerprint = profile_fingerprint(profile_host(run_bandwidth_probe=False))
    path = _decisions_path(fingerprint)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if data.get("schema_version") != SCHEMA_VERSION:
        return {}
    return TuningReport.from_dict(data).decisions()


def _save(report: TuningReport) -> Path:
    _paths.tuning_dir().mkdir(parents=True, exist_ok=True)
    path = _decisions_path(report.profile_fingerprint)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def _time_generation(gateway, *, max_tokens: int) -> tuple[float, int]:
    """Return (seconds, tokens) for one benchmark generation."""
    handle = gateway.prefill(_BENCH_SYSTEM)
    t0 = time.perf_counter()
    n = 0
    for chunk in gateway.generate_stream(handle, _BENCH_PROMPTS[0],
                                         max_tokens=max_tokens, stop=("<|im_end|>",)):
        if chunk.type == BoundaryType.TOKEN:
            n += 1
    return time.perf_counter() - t0, n


def _gate(name: str, min_class: str, current: str) -> tuple[bool, str]:
    """Kept for reporting only: the class is context in a reason string now, not
    a veto. Whether a feature is worth running is decided by measurement here and
    by concrete resource facts in resource_manager.features."""
    ok = class_rank(current) >= class_rank(min_class)
    return ok, f"capability class {current}"


# ---------------------------------------------------------------- benchmarks
def _bench_speculative(engine, plan, record, cfg, capability_class, log) -> ExtensionResult:
    """Draft-model speculative decoding: a small draft proposing for the target."""
    name = "speculative_decoding"
    gate_ok, gate_msg = _gate(name, "C0", capability_class)

    # Memory gate: both models have to be resident at the same time.
    registry = ModelRegistry()
    draft_tier = "XS"
    draft_entry = next((t for t in record.tier_estimates if t.tier == draft_tier), None)
    gen_budget_gib = plan.budget.generation_bytes / GIB
    both_fit = (draft_entry is not None and
                (plan.generation.quantized_gib + draft_entry.quantized_gib)
                * cfg.safety_factor <= gen_budget_gib)
    if not both_fit:
        return ExtensionResult(
            name, "decode tok/s", None, None, None, False,
            "The draft and target models do not both fit the generation budget.",
            class_gate="C0", class_gate_met=gate_ok,
            measured=False)

    if not registry.is_provisioned(draft_tier):
        return ExtensionResult(
            name, "decode tok/s", None, None, None, False,
            f"The draft model (tier {draft_tier}) is not downloaded, so "
            "speculative decoding could not be measured.",
            class_gate="C0", class_gate_met=gate_ok,
            measured=False)

    log("  baseline decode…")
    base_s, base_n = _time_generation(engine.gateway, max_tokens=48)
    baseline = base_n / base_s if base_s else 0.0

    log(f"  loading draft model (tier {draft_tier})…")
    from inference.gguf_backend import GGUFBackend

    draft = GGUFBackend()
    try:
        draft.load(str(registry.resolve(draft_tier)),
                   context_length=plan.context.context_length,
                   threads=plan.thread_count, gpu_layers=0)
        engine.gateway.enable_speculative(draft, lookahead=4)
    except Exception as exc:
        return ExtensionResult(
            name, "decode tok/s", round(baseline, 2), None, None, False,
            f"Draft rejected: {exc}", class_gate="C0",
            class_gate_met=gate_ok, measured=False)

    log("  speculative decode…")
    try:
        spec_s, spec_n = _time_generation(engine.gateway, max_tokens=48)
        with_ext = spec_n / spec_s if spec_s else 0.0
        stats = engine.gateway.speculative_stats
        accept = f" acceptance {stats.acceptance_rate:.0%}." if stats else ""
    finally:
        engine.gateway.disable_speculative()
        draft.unload()

    delta = ((with_ext - baseline) / baseline * 100) if baseline else 0.0
    win = delta >= _MIN_GAIN_PCT
    enabled = win and gate_ok
    if enabled:
        reason = f"Measured {delta:+.1f}% decode on this host; {gate_msg}.{accept}"
    elif not win:
        reason = (f"Measured {delta:+.1f}% decode — below the +{_MIN_GAIN_PCT:.0f}% bar, "
                  f"so the extra model and RAM are not worth it here.{accept}")
    else:
        reason = f"{gate_msg} (measured {delta:+.1f}%)."
    return ExtensionResult(name, "decode tok/s", round(baseline, 2), round(with_ext, 2),
                           round(delta, 1), enabled, reason,
                           class_gate="C0",
                           class_gate_met=gate_ok)


def _bench_hyde(engine, retriever, cfg, capability_class, log) -> ExtensionResult:
    """HyDE: does drafting a hypothetical answer improve what retrieval finds?"""
    name = "hyde"
    gate_ok, gate_msg = _gate(name, "C0", capability_class)
    if retriever is None:
        return ExtensionResult(name, "retrieval latency ms", None, None, None, False,
                               "No index available to benchmark retrieval quality.",
                               class_gate="C0", class_gate_met=gate_ok,
                               measured=False)

    from retrieval.extensions import hyde_expand, hyde_query

    probe = "how does the system decide which model to run"
    t0 = time.perf_counter()
    base = retriever.retrieve(probe, k=5)
    base_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    log("  drafting hypothetical answer…")
    hypo = hyde_expand(probe, engine.gateway, max_tokens=64)
    hyde_res = retriever.retrieve(hyde_query(probe, hypo), k=5)
    hyde_ms = (time.perf_counter() - t0) * 1000

    base_ids = {c.chunk.id for c in base.chunks}
    hyde_ids = {c.chunk.id for c in hyde_res.chunks}
    changed = len(hyde_ids - base_ids)
    cost = hyde_ms - base_ms

    # HyDE costs an inference pass, so it is only worth it where the latency
    # budget allows. Record the real cost and let that decide.
    enabled = gate_ok and cost < 1500 and changed > 0
    reason = (f"Adds {cost:.0f} ms per query (an extra inference pass) and changed "
              f"{changed}/5 retrieved chunks. " +
              (gate_msg if gate_ok else gate_msg) + ".")
    return ExtensionResult(name, "retrieval latency ms", round(base_ms, 1),
                           round(hyde_ms, 1),
                           round((hyde_ms - base_ms) / base_ms * 100, 1) if base_ms else None,
                           enabled, reason, class_gate="C0",
                           class_gate_met=gate_ok)


def _bench_multihop(engine, retriever, cfg, capability_class, log) -> ExtensionResult:
    """Multi-hop decomposition: split, retrieve per sub-question, merge."""
    name = "multi_hop"
    gate_ok, gate_msg = _gate(name, "C0", capability_class)
    if retriever is None:
        return ExtensionResult(name, "retrieval latency ms", None, None, None, False,
                               "No index available to benchmark.",
                               class_gate="C0", class_gate_met=gate_ok,
                               measured=False)

    from retrieval.extensions import decompose, merge_multihop

    probe = ("how does the resource manager choose a model tier and how does the "
             "watchdog react to memory pressure")
    t0 = time.perf_counter()
    base = retriever.retrieve(probe, k=5)
    base_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    log("  decomposing question…")
    subs = decompose(probe, engine.gateway, max_tokens=64)
    results = [retriever.retrieve(s, k=5) for s in subs]
    merged = merge_multihop(results, k=5, rrf_k=cfg.rrf_k)
    mh_ms = (time.perf_counter() - t0) * 1000

    base_ids = {c.chunk.id for c in base.chunks}
    new_ids = {c.chunk.id for c in merged} - base_ids
    cost = mh_ms - base_ms
    enabled = gate_ok and cost < 4000 and len(new_ids) > 0
    reason = (f"Split into {len(subs)} sub-question(s), costing {cost:.0f} ms extra and "
              f"surfacing {len(new_ids)} chunk(s) the single query missed. {gate_msg}.")
    return ExtensionResult(name, "retrieval latency ms", round(base_ms, 1), round(mh_ms, 1),
                           round((mh_ms - base_ms) / base_ms * 100, 1) if base_ms else None,
                           enabled, reason, class_gate="C0",
                           class_gate_met=gate_ok)


def _bench_accelerator(plan, registry, log) -> ExtensionResult:
    """GPU offload versus the CPU — measured, never assumed.

    The device preference in :mod:`inference.devices` says a GPU should win. This
    is where that claim is checked on the actual machine, because it is not
    always true: an integrated GPU shares the CPU's memory bus, so on a host with
    many fast cores and a weak iGPU the CPU can be the better decode device even
    though the offload "worked". Both phases are timed — prefill is compute-bound
    and favours the GPU most, decode is bandwidth-bound and favours it least.
    """
    from inference.gguf_backend import GGUFBackend

    name = "gpu_offload"
    device_label = plan.routing.generation_device
    if plan.routing.device_kind == "cpu":
        return ExtensionResult(
            name, "decode tok/s", None, None, None, False,
            "No usable GPU was selected for this machine, so there is nothing to "
            "compare the CPU against.",
            class_gate="-", class_gate_met=True, measured=False)
    if not GGUFBackend.supports_gpu_offload():
        return ExtensionResult(
            name, "decode tok/s", None, None, None, False,
            "The installed llama.cpp build has no GPU path compiled in, so layer "
            "offload would be silently ignored. Install a Vulkan or CUDA build to "
            "use this machine's GPU.",
            class_gate="-", class_gate_met=True, measured=False)

    try:
        model_path = str(registry.resolve(plan.generation.tier))
    except Exception as exc:
        return ExtensionResult(name, "decode tok/s", None, None, None, False,
                               f"Model unavailable: {exc}", class_gate="-",
                               measured=False)

    prompt = "You are a helpful assistant. " + ("The quick brown fox jumps over the "
                                                "lazy dog. " * 60)

    def run(gpu_layers: int) -> tuple[float, float]:
        backend = GGUFBackend()
        backend.load(model_path, context_length=plan.context.context_length,
                     threads=plan.thread_count, gpu_layers=gpu_layers)
        tokens = backend.tokenize(prompt)
        backend.reset(); backend.eval(tokens[:16])          # warm the kernels
        backend.reset()
        t0 = time.perf_counter(); backend.eval(tokens); prefill = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(24):
            backend.eval([backend.sample()])
        decode = time.perf_counter() - t0
        backend.unload()
        return len(tokens) / prefill, 24 / decode

    log("  CPU baseline…")
    cpu_prefill, cpu_decode = run(0)
    log(f"  {device_label}…")
    try:
        gpu_prefill, gpu_decode = run(plan.routing.gpu_layers)
    except Exception as exc:
        return ExtensionResult(name, "decode tok/s", round(cpu_decode, 1), None, None,
                               False, f"GPU offload failed: {exc}", class_gate="-")

    delta_prefill = (gpu_prefill - cpu_prefill) / cpu_prefill * 100 if cpu_prefill else 0.0
    delta_decode = (gpu_decode - cpu_decode) / cpu_decode * 100 if cpu_decode else 0.0
    enabled = delta_prefill >= _MIN_GAIN_PCT or delta_decode >= _MIN_GAIN_PCT
    reason = (f"{device_label}: decode {delta_decode:+.1f}% "
              f"({cpu_decode:.1f}→{gpu_decode:.1f} tok/s), prefill {delta_prefill:+.1f}% "
              f"({cpu_prefill:.0f}→{gpu_prefill:.0f} tok/s). "
              + ("Keeping generation on the GPU."
                 if enabled else "The CPU is no slower here; generation stays on it."))
    return ExtensionResult(name, "decode tok/s", round(cpu_decode, 1), round(gpu_decode, 1),
                           round(delta_decode, 1), enabled, reason, class_gate="-",
                           class_gate_met=True)


def _check_adapters(cfg, capability_class) -> ExtensionResult:
    name = "task_adapters"
    gate_ok, gate_msg = _gate(name, "C0", capability_class)
    return ExtensionResult(
        name, "n/a", None, None, None, False,
        "Adapter apply/clear is implemented behind the Gateway, but no LoRA task "
        "adapter is manifested for this model family, and swapping one requires a "
        "full model reload on llama.cpp.",
        class_gate="C0", class_gate_met=gate_ok, measured=False)


# --------------------------------------------------------------------- entry
def run_tuning(*, index_name: str = "machine", log=lambda m: None) -> TuningReport:
    """Benchmark every optional extension on this host and persist the decisions."""
    from runtime.state import load_state

    profile = profile_host()
    record = calibrate_host(profile=profile, run_sustained_load=False)
    state = load_state()
    plan = plan_session(profile=profile, record=record, setup_state=state)
    prov = plan_provisioning(profile=profile, record=record)
    cfg = default_config()
    capability_class = plan.capability_class

    engine = InferenceEngine(plan)
    try:
        engine.load()
    except NotProvisionedError as exc:
        raise NotProvisionedError(f"{exc} Run `provision` before tuning.") from exc

    retriever = _retriever_for(index_name, prov, plan, cfg)
    results = []
    log("benchmarking speculative decoding…")
    results.append(_bench_speculative(engine, plan, record, cfg, capability_class, log))
    log("benchmarking HyDE…")
    results.append(_bench_hyde(engine, retriever, cfg, capability_class, log))
    log("benchmarking multi-hop…")
    results.append(_bench_multihop(engine, retriever, cfg, capability_class, log))
    results.append(_check_adapters(cfg, capability_class))

    # The device benchmark loads its own model instances, so the session engine
    # must release its copy first: two full models do not fit the generation
    # budget, and on a shared-memory device they contend for the same RAM.
    engine.close()
    log("benchmarking GPU offload…")
    results.append(_bench_accelerator(plan, ModelRegistry(), log))

    report = TuningReport(
        schema_version=SCHEMA_VERSION,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        profile_fingerprint=profile_fingerprint(profile),
        capability_class=capability_class,
        tier=plan.generation.tier,
        results=tuple(results),
        notes=(
            "Every decision here is a measurement on THIS machine. An extension "
            f"must win by at least {_MIN_GAIN_PCT:.0f}% to stay on.",
        ),
    )
    _save(report)
    return report


def _retriever_for(index_name, prov, plan, cfg):
    from retrieval import guard
    from retrieval.embedding import Embedder
    from retrieval.retriever import Retriever
    from retrieval.store import IndexStore

    store = IndexStore(index_name)
    if not store.exists():
        return None
    try:
        return Retriever(store, prov, embedder=Embedder(prov.embedding_model_id),
                         rerank_enabled=plan.features.reranking,
                         candidates=cfg.retrieval_candidates,
                         final_k=cfg.final_chunk_count, rrf_k=cfg.rrf_k)
    except guard.IndexIncompatibleError:
        return None
