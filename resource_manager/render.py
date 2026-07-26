"""Human-readable rendering of the Resource Manager plans (dev/operator view)."""

from __future__ import annotations

from .models import ProvisioningPlan, SessionPlan

GIB = 1024 ** 3
MIB = 1024 ** 2


def _line(label: str, value: str, width: int = 26) -> str:
    return f"  {label:<{width}} {value}"


def _gib(n: int | None) -> str:
    if n is None:
        return "—"
    return f"{n / GIB:.2f} GiB"


def render_provisioning(p: ProvisioningPlan) -> str:
    out: list[str] = []
    add = out.append
    add("=" * 70)
    add(" ARIA — Provisioning Plan (Phase 3, PINNED)")
    add("=" * 70)
    add(_line("Schema", p.schema_version))
    add(_line("Plan version", p.plan_version))
    add(_line("Created (UTC)", p.created_at))
    add(_line("Embedding model", f"{p.embedding_model_id} v{p.embedding_model_version}"))
    add(_line("Reranker family", p.reranker_family or "— (disabled at this class)"))
    add(_line("Tokenizer", p.tokenizer_id))
    add(_line("Index schema", p.index_schema_version))
    add(_line("Chunk (prose)", f"{p.chunk_prose_tokens} tok, overlap {p.chunk_prose_overlap_tokens}"))
    add(_line("Chunk (code)", p.chunk_code_strategy))
    add("  (pinned: a Session Plan can never change these; re-provision rebuilds indices)")
    add("=" * 70)
    return "\n".join(out)


def render_session(s: SessionPlan) -> str:
    out: list[str] = []
    add = out.append
    b = s.budget

    add("=" * 70)
    add(" ARIA — Session Plan (Phase 3, floating)")
    add("=" * 70)
    add(_line("Schema", s.schema_version))
    add(_line("Generated (UTC)", s.generated_at))
    add(_line("Capability class", s.capability_class))
    add(_line("Assumes provisioning", s.provisioning_plan_version))
    add(_line("Degraded", "yes" if s.degraded else "no"))
    add("")

    add("MEMORY BUDGET (fractions of B resolved to absolutes, §14)")
    add(_line("RAM total / available", f"{_gib(b.ram_total_bytes)} / {_gib(b.ram_available_bytes)}"))
    add(_line("Reserve (OS + apps)", _gib(b.reserve_bytes)))
    add(_line("Assistant budget B", _gib(b.assistant_budget_bytes)))
    add(_line("  generation (0.60)", _gib(b.generation_bytes)))
    add(_line("  kv cache (0.22)", _gib(b.kv_cache_bytes)))
    add(_line("  encoder (0.10)", _gib(b.encoder_bytes)))
    add(_line("  retrieval cache (0.03)", _gib(b.retrieval_cache_bytes)))
    add(_line("  orchestrator (0.05)", _gib(b.orchestrator_bytes)))
    add("")

    g = s.generation
    add("GENERATION")
    add(_line("Tier", f"{g.tier}  (~{g.params_b:.1f}B, {g.quantized_gib:.1f} GiB quantized)"))
    add(_line("Fits gen budget", "yes" if g.fits_generation_budget else "NO"))
    add(_line("Est. decode", f"{g.est_decode_tok_s} tok/s  (SLO met: {'yes' if g.meets_decode_slo else 'no'})"))
    add(_line("Model file", g.model_file))
    add("")

    c = s.context
    add("CONTEXT")
    add(_line("Context length", f"{c.context_length} tokens"))
    add(_line("KV footprint / budget", f"{_gib(c.kv_footprint_bytes)} / {_gib(c.kv_budget_bytes)}"))
    add(_line("Est. prefill / TTFT", f"{c.est_prefill_tok_s} tok/s / {c.est_ttft_s} s "
             f"(budget {c.ttft_budget_s} s, met: {'yes' if c.meets_ttft_slo else 'no'})"))
    if c.kv_metadata_estimated:
        add("  (KV footprint from representative architecture; real metadata in Phase 4)")
    add("")

    r = s.routing
    add("ROUTING & THREADS")
    add(_line("Threads", str(s.thread_count)))
    add(_line("Prefill / decode", f"{r.prefill_target} / {r.decode_target}"))
    add(_line("Embed / rerank / index", f"{r.embedding_target} / {r.rerank_target} / {r.index_search_target}"))
    add(_line("iGPU offload layers", str(r.igpu_offload_layers)))
    add("")

    f = s.features
    add("FEATURE GATES (by class)")
    add(_line("reranking", _yn(f.reranking)))
    add(_line("speculative decoding", _yn(f.speculative_decoding)))
    add(_line("adapters", _yn(f.adapters)))
    add(_line("HyDE / multi-hop", f"{_yn(f.hyde)} / {_yn(f.multi_hop)}"))
    add(_line("code execution", _yn(f.code_execution)))
    add("")

    if s.degradation_trace:
        add("DEGRADATION LADDER (steps applied, §16)")
        for step in s.degradation_trace:
            add(f"  {step.rung}. {step.name} — {step.reason}")
        add("")

    if s.warnings:
        add("NOTES & WARNINGS")
        for w in s.warnings:
            add(f"  • {w}")
        add("")

    add("=" * 70)
    return "\n".join(out)


def _yn(b: bool) -> str:
    return "on" if b else "off"
