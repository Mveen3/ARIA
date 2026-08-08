"""ARIA command-line entry point (Phases 1–8).

Subcommands:
    python cli.py profile      # Phase 1 — host Capability Profile
    python cli.py calibrate    # Phase 2 — measured Calibration Record + final class
    python cli.py plan         # Phase 3 — Resource Manager plans (session/provisioning)

Backward-compatible: `python cli.py` with no subcommand (or only profile flags)
still runs `profile`, as documented in the Phase 1 guide.

Console commands (after `pip install -e .`):
    aria-profile      → profile
    aria-calibrate    → calibrate
    aria-plan         → plan
    aria              → dispatches on the subcommand
"""

from __future__ import annotations

import argparse
import json
import sys

_PROFILE_HELP = "Detect the host and emit its Capability Profile (Phase 1)."
_CALIBRATE_HELP = "Measure host throughput and finalize the Capability Class (Phase 2)."
_PLAN_HELP = "Resolve the Resource Manager plans: budgets, tier, context, routing (Phase 3)."
_PROVISION_HELP = "Download + integrity-verify the model for this machine's tier (Phase 4)."
_GENERATE_HELP = "Run a real on-device generation through the Inference Gateway (Phase 4)."
_RECALIBRATE_HELP = "Measure real decode/prefill and fold it back into calibration (Phase 4)."
_INDEX_HELP = "Ingest documents/code into the local knowledge base (Phase 5)."
_SEARCH_HELP = "Retrieve source-tagged chunks from the local knowledge base (Phase 5)."
_AGENT_HELP = "Answer a query with the reason-act agent: inference + retrieval + sandboxed tools (Phase 6)."
_CHAT_HELP = "Interactive multi-turn chat in the terminal (Phase 7)."
_SERVE_HELP = "Start the loopback HTTP API + local web UI (Phase 7)."
_TUNE_HELP = "Benchmark the optional extensions on THIS host and enable only what wins (Phase 8)."


def _positive(kind: type, what: str):
    """argparse type that rejects non-positive values.

    Nonsense values used to sail through and be silently clamped deep in a probe
    or a slice, producing a confident-looking result for a request that never
    made sense — `--duration -5` still reported a 1s measurement.
    """
    def parse(raw: str):
        try:
            value = kind(raw)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{what} must be a number, got {raw!r}") from None
        if value <= 0:
            raise argparse.ArgumentTypeError(f"{what} must be greater than 0, got {raw}")
        return value
    return parse


# --------------------------------------------------------------------------- #
# profile subcommand                                                          #
# --------------------------------------------------------------------------- #
def _add_profile_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true",
                   help="Emit the profile as JSON instead of human-readable text.")
    p.add_argument("-o", "--output", metavar="FILE", help="Write output to FILE.")
    p.add_argument("--no-bandwidth", action="store_true",
                   help="Skip the memory-bandwidth micro-probe.")
    p.add_argument("--data-path", metavar="DIR",
                   help="Volume to report disk facts for (default: current directory).")
    p.add_argument("--indent", type=int, default=2, help="JSON indent (0 = compact).")


def cmd_profile(args: argparse.Namespace) -> int:
    from profiler import profile_host
    from profiler.render import render_text

    profile = profile_host(
        run_bandwidth_probe=not args.no_bandwidth,
        data_path=args.data_path,
    )
    if args.json:
        indent = args.indent if args.indent > 0 else None
        rendered = json.dumps(profile.to_dict(), indent=indent)
    else:
        rendered = render_text(profile)
    return _emit(rendered, args.output, "profile", args.json)


# --------------------------------------------------------------------------- #
# calibrate subcommand                                                        #
# --------------------------------------------------------------------------- #
def _add_calibrate_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true",
                   help="Emit the calibration record as JSON instead of text.")
    p.add_argument("-o", "--output", metavar="FILE", help="Write output to FILE.")
    p.add_argument("--duration", type=_positive(float, "--duration"), default=30.0,
                   metavar="SECONDS",
                   help="Sustained-load probe duration (default 30; try 60 for a firmer read).")
    p.add_argument("--no-sustained", action="store_true",
                   help="Skip the all-core sustained-load probe (no CPU pegging).")
    p.add_argument("--refresh", action="store_true",
                   help="Force a fresh calibration, ignoring and overwriting any cache.")
    p.add_argument("--no-cache", action="store_true",
                   help="Do not read or write the on-disk calibration cache.")
    p.add_argument("--indent", type=int, default=2, help="JSON indent (0 = compact).")


def cmd_calibrate(args: argparse.Namespace) -> int:
    from calibration import calibrate_host
    from calibration.render import render_text

    if not args.no_sustained and not args.json:
        print(
            f"[calibrate] Running the sustained-load probe for ~{args.duration:.0f}s — "
            "this pegs all CPU cores and will spin the fans. Use --no-sustained to skip.",
            file=sys.stderr,
        )

    record = calibrate_host(
        sustained_duration_s=args.duration,
        run_sustained_load=not args.no_sustained,
        use_cache=not args.no_cache,
        refresh=args.refresh,
    )
    if args.json:
        indent = args.indent if args.indent > 0 else None
        rendered = json.dumps(record.to_dict(), indent=indent)
    else:
        rendered = render_text(record)
    return _emit(rendered, args.output, "calibration record", args.json)


# --------------------------------------------------------------------------- #
# plan subcommand                                                             #
# --------------------------------------------------------------------------- #
def _add_plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--provisioning", action="store_true",
                   help="Show the pinned Provisioning Plan instead of the Session Plan.")
    p.add_argument("--reprovision", action="store_true",
                   help="Force a new Provisioning Plan (would rebuild indices in Phase 5).")
    p.add_argument("--available-gib", type=float, metavar="GIB",
                   help="Override current available RAM (GiB) — useful to see degradation.")
    p.add_argument("--full-calibration", action="store_true",
                   help="Run the full sustained-load calibration (default reuses/skips it).")
    p.add_argument("--json", action="store_true", help="Emit the plan as JSON.")
    p.add_argument("-o", "--output", metavar="FILE", help="Write output to FILE.")
    p.add_argument("--indent", type=int, default=2, help="JSON indent (0 = compact).")


def cmd_plan(args: argparse.Namespace) -> int:
    from calibration import calibrate_host
    from profiler import profile_host
    from resource_manager import render
    from resource_manager.degradation import CannotFitError
    from resource_manager.planner import plan_provisioning, plan_session

    profile = profile_host()
    record = calibrate_host(profile=profile, run_sustained_load=args.full_calibration)

    override = None
    if args.available_gib is not None:
        override = int(args.available_gib * (1024 ** 3))

    if args.provisioning:
        plan = plan_provisioning(profile=profile, record=record, reprovision=args.reprovision)
        rendered = (json.dumps(plan.to_dict(), indent=_json_indent(args))
                    if args.json else render.render_provisioning(plan))
        return _emit(rendered, args.output, "provisioning plan", args.json)

    try:
        plan = plan_session(profile=profile, record=record, available_bytes_override=override)
    except CannotFitError as exc:
        # §16: degradation reached minimal mode and still cannot fit — stop and
        # report the unmet requirement rather than swapping to disk.
        print(f"ARIA cannot start on this host right now:\n  {exc}", file=sys.stderr)
        return 2

    rendered = (json.dumps(plan.to_dict(), indent=_json_indent(args))
                if args.json else render.render_session(plan))
    return _emit(rendered, args.output, "session plan", args.json)


def _json_indent(args: argparse.Namespace) -> int | None:
    return args.indent if args.indent > 0 else None


# --------------------------------------------------------------------------- #
# provision / generate / recalibrate subcommands (Phase 4)                    #
# --------------------------------------------------------------------------- #
def _selected_tier(profile, record) -> str:
    from resource_manager.planner import plan_session
    return plan_session(profile=profile, record=record).generation.tier


def _add_provision_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tier", metavar="TIER",
                   help="Override the tier to provision (default: what the Resource Manager selects).")


def _provision_hint(tier: str | None) -> str:
    """The exact command that provisions `tier`.

    The tier is always named: the Resource Manager picks it from *live* free RAM,
    so a bare `provision` run minutes later can legitimately choose a different
    tier than the one that just failed to load — which would leave the user
    re-running a command that never fixes anything.
    """
    suffix = f" --tier {tier}" if tier else ""
    return f"Run:  python cli.py provision{suffix}"


def _planned_tier() -> str | None:
    """The tier the Resource Manager would pick right now, or None if unknowable.

    Used only to make an error message actionable, so any failure here is not
    worth surfacing — the hint just falls back to the untiered command.
    """
    try:
        from calibration import calibrate_host
        from profiler import profile_host
        profile = profile_host(run_bandwidth_probe=False)
        record = calibrate_host(profile=profile, run_sustained_load=False)
        return _selected_tier(profile, record)
    except Exception:
        return None


def cmd_provision(args: argparse.Namespace) -> int:
    from calibration import calibrate_host
    from inference.registry import IntegrityError, ModelRegistry, NotProvisionedError
    from profiler import profile_host

    registry = ModelRegistry()
    tier = args.tier
    if tier is None:
        profile = profile_host()
        record = calibrate_host(profile=profile, run_sustained_load=False)
        tier = _selected_tier(profile, record)
        print(f"[provision] Resource Manager selected tier {tier} for this machine.",
              file=sys.stderr)
    try:
        path = registry.provision(tier)
    except IntegrityError as exc:
        print(f"Integrity check failed:\n{exc}", file=sys.stderr)
        return 2
    except NotProvisionedError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"Provisioned and verified: {path}")
    return 0


def _add_generate_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("prompt", nargs="+", help="The user prompt to answer.")
    p.add_argument("--max-tokens", type=_positive(int, "--max-tokens"), default=256,
                   help="Max tokens to generate.")
    p.add_argument("--system", default=None, help="Override the system prompt.")


def cmd_generate(args: argparse.Namespace) -> int:
    from calibration import calibrate_host
    from inference.engine import DEFAULT_SYSTEM, InferenceEngine
    from inference.models import BoundaryType
    from inference.registry import NotProvisionedError
    from profiler import profile_host
    from resource_manager.planner import plan_session

    profile = profile_host()
    record = calibrate_host(profile=profile, run_sustained_load=False)
    plan = plan_session(profile=profile, record=record)

    print(f"[generate] class {plan.capability_class} · tier {plan.generation.tier} · "
          f"ctx {plan.context.context_length} · {plan.thread_count} threads · loading model…",
          file=sys.stderr)
    engine = InferenceEngine(plan)
    try:
        engine.load()
    except NotProvisionedError as exc:
        print(f"{exc}\n{_provision_hint(plan.generation.tier)}", file=sys.stderr)
        return 2

    prompt = " ".join(args.prompt)
    system = args.system or DEFAULT_SYSTEM
    for chunk in engine.chat_stream(prompt, system=system, max_tokens=args.max_tokens):
        if chunk.type == BoundaryType.TOKEN:
            print(chunk.text, end="", flush=True)
        elif chunk.type == BoundaryType.TOOL_CALL:
            print(f"\n[tool-call boundary] {chunk.payload}", file=sys.stderr)
    print()  # newline after the answer

    s = engine.gateway.last_stats
    if s:
        print(f"[stats] prefill {s.prefill_tok_s} tok/s ({s.prompt_tokens} tok) · "
              f"decode {s.decode_tok_s} tok/s ({s.generated_tokens} tok) · "
              f"prefix-cache hit: {s.prefix_cache_hit}", file=sys.stderr)
    engine.close()
    return 0


def _add_recalibrate_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-tokens", type=_positive(int, "--max-tokens"), default=96,
                   help="Tokens to generate while measuring (default 96).")


def cmd_recalibrate(args: argparse.Namespace) -> int:
    from calibration import calibrate_host
    from inference.engine import InferenceEngine
    from inference.recalibrate import measure_throughput, recalibrate_and_cache
    from inference.registry import NotProvisionedError
    from profiler import profile_host
    from resource_manager.planner import plan_session

    profile = profile_host()
    record = calibrate_host(profile=profile, run_sustained_load=False)
    plan = plan_session(profile=profile, record=record)
    tier = plan.generation.tier

    old = next((t for t in record.tier_estimates if t.tier == tier), None)
    engine = InferenceEngine(plan)
    try:
        engine.load()
    except NotProvisionedError as exc:
        print(f"{exc}\n{_provision_hint(tier)}", file=sys.stderr)
        return 2

    print(f"[recalibrate] measuring real decode/prefill for tier {tier}…", file=sys.stderr)
    stats = measure_throughput(engine.gateway, max_tokens=args.max_tokens)
    recalibrate_and_cache(record, tier, stats)
    engine.close()

    print(f"Tier {tier} — measured on this host (replaces the roofline estimate):")
    if old:
        print(f"  decode  : estimated {old.est_decode_tok_s} tok/s  →  measured {stats.decode_tok_s} tok/s")
        print(f"  prefill : estimated {old.est_prefill_tok_s} tok/s  →  measured {stats.prefill_tok_s} tok/s")
    else:
        print(f"  decode {stats.decode_tok_s} tok/s · prefill {stats.prefill_tok_s} tok/s")
    print("Calibration cache updated; the next `plan` uses the measured numbers.")
    return 0


# --------------------------------------------------------------------------- #
# index / search subcommands (Phase 5)                                        #
# --------------------------------------------------------------------------- #
def _add_index_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("paths", nargs="*", default=["."],
                   help="Files/folders to index (default: current directory).")
    p.add_argument("--name", default="default", help="Index name (default: 'default').")
    p.add_argument("--no-pdf", action="store_true", help="Skip PDF extraction.")


def cmd_index(args: argparse.Namespace) -> int:
    import os

    from calibration import calibrate_host
    from inference.registry import ModelRegistry
    from profiler import profile_host
    from resource_manager.planner import plan_provisioning
    from retrieval.embedding import Embedder
    from retrieval.ingest import ingest_paths
    from retrieval.store import IndexStore

    # Catch mistyped paths here. Ingest treats an unreadable path as "no content",
    # so a typo would otherwise write a valid-but-empty index and exit 0 — the
    # failure only surfaces much later, as a search that matches nothing.
    missing = [p for p in args.paths if not os.path.exists(p)]
    if missing:
        print("No such path(s): " + ", ".join(missing), file=sys.stderr)
        return 2

    profile = profile_host()
    record = calibrate_host(profile=profile, run_sustained_load=False)
    plan = plan_provisioning(profile=profile, record=record)

    registry = ModelRegistry()
    if not registry.is_embedding_provisioned(plan.embedding_model_id):
        print(f"[index] provisioning pinned embedding model {plan.embedding_model_id}…",
              file=sys.stderr)
        registry.provision_embedding(plan.embedding_model_id)

    embedder = Embedder(plan.embedding_model_id, registry=registry)
    embedder.load()
    store = IndexStore(args.name)
    paths = args.paths or ["."]
    print(f"[index] ingesting {paths} into index '{args.name}' with {plan.embedding_model_id}…",
          file=sys.stderr)
    stats = ingest_paths(paths, plan=plan, store=store, embedder=embedder,
                         pdf=not args.no_pdf,
                         progress=lambda m: print(f"  {m}", file=sys.stderr))
    print(f"Indexed: {stats.files_seen} files "
          f"({stats.files_embedded} embedded, {stats.files_reused} reused, "
          f"{stats.files_removed} removed) · {stats.chunks_total} chunks · "
          f"{stats.seconds:.1f}s → {store.dir}")
    return 0


def _add_search_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("query", nargs="+", help="The search query.")
    p.add_argument("--name", default="default", help="Index name (default: 'default').")
    p.add_argument("-k", "--top-k", type=_positive(int, "--top-k"), default=6,
                   help="Number of chunks to return.")
    p.add_argument("--json", action="store_true", help="Emit results as JSON.")


def cmd_search(args: argparse.Namespace) -> int:
    from calibration import calibrate_host
    from profiler import profile_host
    from resource_manager.config import default_config
    from resource_manager.planner import plan_provisioning, plan_session
    from retrieval import guard
    from retrieval.embedding import Embedder
    from retrieval.render import render_result
    from retrieval.retriever import Retriever
    from retrieval.store import IndexStore

    profile = profile_host()
    record = calibrate_host(profile=profile, run_sustained_load=False)
    plan = plan_provisioning(profile=profile, record=record)
    session = plan_session(profile=profile, record=record)
    cfg = default_config()

    store = IndexStore(args.name)
    embedder = Embedder(plan.embedding_model_id)
    try:
        retriever = Retriever(
            store, plan, embedder=embedder,
            rerank_enabled=session.features.reranking,
            candidates=cfg.retrieval_candidates, final_k=args.top_k, rrf_k=cfg.rrf_k)
    except guard.IndexIncompatibleError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    result = retriever.retrieve(" ".join(args.query), k=args.top_k)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(render_result(result))
    return 0


# --------------------------------------------------------------------------- #
# agent subcommand (Phase 6)                                                  #
# --------------------------------------------------------------------------- #
def _add_agent_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("query", nargs="+", help="What to ask the agent.")
    p.add_argument("--index", default="aria", help="Knowledge-base index name for `retrieve`.")
    p.add_argument("--workspace", default="workspace", help="Sandbox workspace (writable).")
    p.add_argument("--max-steps", type=_positive(int, "--max-steps"), default=6,
                   help="Max reason-act steps per turn.")
    p.add_argument("--no-exec", action="store_true",
                   help="Disable sandboxed run_code/run_shell (they are on by default here).")
    p.add_argument("--no-write", action="store_true", help="Disable write_file.")
    p.add_argument("--no-ground", action="store_true",
                   help="Don't auto-retrieve context; let the model call `retrieve` itself.")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Stream the model's raw reasoning tokens to stderr.")
    p.add_argument("--json", action="store_true", help="Emit the full trace as JSON.")


def cmd_agent(args: argparse.Namespace) -> int:
    from pathlib import Path

    from calibration import calibrate_host
    from inference.engine import InferenceEngine
    from inference.registry import NotProvisionedError
    from orchestration.orchestrator import Orchestrator
    from orchestration.sandbox import Sandbox
    from orchestration.tools import ToolRegistry
    from profiler import profile_host
    from resource_manager.config import default_config
    from resource_manager.planner import plan_provisioning, plan_session

    profile = profile_host()
    record = calibrate_host(profile=profile, run_sustained_load=False)
    session = plan_session(profile=profile, record=record)
    prov = plan_provisioning(profile=profile, record=record)
    cfg = default_config()

    if not Sandbox.available():
        print("Cannot run the agent: bubblewrap (bwrap) is not installed, so tools "
              "cannot be OS-sandboxed (§26). Install: conda install -c conda-forge bubblewrap.",
              file=sys.stderr)
        return 2

    # Load the generation model (Phase 4) under the Session Plan.
    engine = InferenceEngine(session)
    try:
        engine.load()
    except NotProvisionedError as exc:
        print(f"{exc}\n{_provision_hint(session.generation.tier)}", file=sys.stderr)
        return 2

    # Wire retrieval (Phase 5) if an index exists.
    retriever = _build_retriever(args.index, prov, session, cfg)

    # Read-only roots: the project + any indexed folders (your chosen scope).
    read_roots = [str(Path.cwd())] + list(cfg.indexed_folders)
    sandbox = Sandbox(args.workspace, read_roots, network=cfg.sandbox_network)
    allow_exec = not args.no_exec        # enabled by default (your machine policy)
    tools = ToolRegistry(sandbox=sandbox, read_roots=read_roots, retriever=retriever,
                         allow_exec=allow_exec, allow_write=not args.no_write)

    tool_names = ", ".join(t.name for t in tools.specs())
    print(f"[agent] class {session.capability_class} · tier {session.generation.tier} · "
          f"tools: {tool_names} · workspace: {sandbox.workspace}", file=sys.stderr)
    print(f"[agent] sandbox: bwrap (network={cfg.sandbox_network}, workspace-only writes)"
          + (" · code-exec ON" if allow_exec else " · code-exec OFF"), file=sys.stderr)

    orch = Orchestrator(engine.gateway, tools, retriever=retriever,
                        max_steps=args.max_steps,
                        ground_with_retrieval=not args.no_ground)
    query = " ".join(args.query)

    for ev in orch.run_stream(query):
        _render_agent_event(ev, verbose=args.verbose)
    result = orch.last_result
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        # stdout carries only the clean final answer (pipeable).
        print(result.answer)
    engine.close()
    return 0


def _build_retriever(index_name, prov, session, cfg):
    from retrieval import guard
    from retrieval.embedding import Embedder
    from retrieval.retriever import Retriever
    from retrieval.store import IndexStore

    store = IndexStore(index_name)
    if not store.exists():
        print(f"[agent] no index '{index_name}' — retrieve tool disabled "
              f"(build one with: python cli.py index . --name {index_name})", file=sys.stderr)
        return None
    try:
        return Retriever(store, prov, embedder=Embedder(prov.embedding_model_id),
                         rerank_enabled=session.features.reranking,
                         candidates=cfg.retrieval_candidates, final_k=cfg.final_chunk_count,
                         rrf_k=cfg.rrf_k)
    except guard.IndexIncompatibleError as exc:
        print(f"[agent] index unusable ({exc}); retrieve disabled.", file=sys.stderr)
        return None


def _render_agent_event(ev: dict, *, verbose: bool = False) -> None:
    """Render the reasoning trace to STDERR. STDOUT receives only the final
    answer (printed once by the caller), so the command stays pipeable and the
    answer is never duplicated."""
    t = ev.get("type")
    if t == "grounding":
        srcs = ", ".join(ev["sources"][:3])
        more = "" if ev["count"] <= 3 else f" (+{ev['count'] - 3} more)"
        print(f"  \033[35m⁂ grounded on {ev['count']} chunk(s): {srcs}{more}\033[0m",
              file=sys.stderr, flush=True)
    elif t == "token":
        if verbose:
            print(f"\033[90m{ev['text']}\033[0m", end="", file=sys.stderr, flush=True)
    elif t == "tool_call":
        print(f"\n  \033[36m→ tool: {ev['name']}({_fmt_args(ev['args'])})\033[0m",
              file=sys.stderr, flush=True)
    elif t == "observation":
        status = "ok" if ev["ok"] else "error"
        lines = ev["text"].strip().splitlines()
        preview = " ⏎ ".join(l.strip() for l in lines[:6])[:300]
        if len(lines) > 6:
            preview += f" … (+{len(lines) - 6} lines)"
        print(f"  \033[90m← {ev['name']} [{status}]: {preview}\033[0m",
              file=sys.stderr, flush=True)
    elif t == "limit":
        print(f"\n[agent] hit step limit ({ev['steps']}).", file=sys.stderr)


def _fmt_args(args: dict) -> str:
    return ", ".join(f"{k}={str(v)[:40]!r}" for k, v in args.items())


# --------------------------------------------------------------------------- #
# chat / serve subcommands (Phase 7 — Interface Layer)                        #
# --------------------------------------------------------------------------- #
def _add_session_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--index", default="aria", help="Knowledge-base index name.")
    p.add_argument("--workspace", default="workspace", help="Sandbox workspace.")
    p.add_argument("--max-steps", type=_positive(int, "--max-steps"), default=6,
                   help="Max reason-act steps per turn.")
    p.add_argument("--no-exec", action="store_true", help="Disable sandboxed code execution.")
    p.add_argument("--no-write", action="store_true", help="Disable write_file.")
    p.add_argument("--no-ground", action="store_true", help="Disable automatic retrieval.")


def _build_session(args: argparse.Namespace):
    from interface.session import AriaSession
    from orchestration.sandbox import Sandbox

    if not Sandbox.available():
        print("Cannot start: bubblewrap (bwrap) is missing, so tools cannot be "
              "OS-sandboxed (§26). Install: conda install -c conda-forge bubblewrap.",
              file=sys.stderr)
        return None
    print("[aria] loading model and indices…", file=sys.stderr)
    return AriaSession(
        index_name=args.index, workspace=args.workspace, max_steps=args.max_steps,
        allow_exec=not args.no_exec, allow_write=not args.no_write,
        ground=not args.no_ground)


def _add_chat_args(p: argparse.ArgumentParser) -> None:
    _add_session_args(p)
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Stream raw reasoning tokens.")


def cmd_chat(args: argparse.Namespace) -> int:
    from inference.registry import NotProvisionedError
    from interface.repl import run_repl

    try:
        session = _build_session(args)
    except NotProvisionedError as exc:
        print(f"{exc}\n{_provision_hint(_planned_tier())}", file=sys.stderr)
        return 2
    if session is None:
        return 2
    return run_repl(session, verbose=args.verbose)


def _add_serve_args(p: argparse.ArgumentParser) -> None:
    _add_session_args(p)
    p.add_argument("--port", type=_positive(int, "--port"), default=8765,
                   help="Loopback port (default 8765).")
    p.add_argument("--host", default="127.0.0.1",
                   help="Bind host — loopback addresses only; anything else is refused.")
    p.add_argument("--token", help="Use a fixed API token instead of generating one.")
    p.add_argument("--open", action="store_true", help="Open the UI in your browser.")
    p.add_argument("-v", "--verbose", action="store_true", help="Log HTTP requests.")


def cmd_serve(args: argparse.Namespace) -> int:
    from inference.registry import NotProvisionedError
    from interface.api import LoopbackOnlyError, serve

    try:
        session = _build_session(args)
    except NotProvisionedError as exc:
        print(f"{exc}\n{_provision_hint(_planned_tier())}", file=sys.stderr)
        return 2
    if session is None:
        return 2
    try:
        serve(session, host=args.host, port=args.port, token=args.token,
              verbose=args.verbose, open_browser=args.open)
    except LoopbackOnlyError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


# --------------------------------------------------------------------------- #
# tune subcommand (Phase 8 — self-tuning)                                     #
# --------------------------------------------------------------------------- #
def _add_tune_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--index", default="aria", help="Index used for retrieval benchmarks.")
    p.add_argument("--json", action="store_true", help="Emit the tuning report as JSON.")
    p.add_argument("--show", action="store_true",
                   help="Show the saved decisions without re-benchmarking.")


def cmd_tune(args: argparse.Namespace) -> int:
    from benchmark import load_decisions, run_tuning
    from inference.registry import NotProvisionedError

    if args.show:
        decisions = load_decisions()
        if not decisions:
            print("No tuning report yet — run `python cli.py tune`.", file=sys.stderr)
            return 1
        print(json.dumps(decisions, indent=2))
        return 0

    print("[tune] benchmarking optional extensions on this host "
          "(each must clear its class gate AND win here)…", file=sys.stderr)
    try:
        report = run_tuning(index_name=args.index,
                            log=lambda m: print(f"  {m}", file=sys.stderr))
    except NotProvisionedError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    print("=" * 74)
    print(f" ARIA — Self-Tuning Report (Phase 8)   class {report.capability_class} · "
          f"tier {report.tier}")
    print("=" * 74)
    for r in report.results:
        mark = "✓ ENABLED " if r.enabled else "✗ disabled"
        delta = f"{r.delta_pct:+.1f}%" if r.delta_pct is not None else "—"
        measured = "" if r.measured else "  (not measured)"
        print(f"\n{mark} {r.name}{measured}")
        if r.baseline is not None:
            print(f"    {r.metric}: baseline {r.baseline} → {r.with_extension}  ({delta})")
        print(f"    {r.reason}")
    print("\n" + "\n".join(f"  • {n}" for n in report.notes))
    print("\nDecisions saved; the next `plan`/`chat`/`serve` will honour them.")
    print("=" * 74)
    return 0


# --------------------------------------------------------------------------- #
# dispatch                                                                    #
# --------------------------------------------------------------------------- #
def _emit(rendered: str, output: str | None, what: str, is_json: bool) -> int:
    if output:
        with open(output, "w", encoding="utf-8") as fh:
            fh.write(rendered + "\n")
        print(f"Wrote {'JSON' if is_json else what} to {output}", file=sys.stderr)
    else:
        print(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aria", description="ARIA — adaptive on-device assistant (Phases 1–4).")
    sub = parser.add_subparsers(dest="command")
    p_profile = sub.add_parser("profile", help=_PROFILE_HELP, description=_PROFILE_HELP)
    _add_profile_args(p_profile)
    p_profile.set_defaults(func=cmd_profile)
    p_cal = sub.add_parser("calibrate", help=_CALIBRATE_HELP, description=_CALIBRATE_HELP)
    _add_calibrate_args(p_cal)
    p_cal.set_defaults(func=cmd_calibrate)
    p_plan = sub.add_parser("plan", help=_PLAN_HELP, description=_PLAN_HELP)
    _add_plan_args(p_plan)
    p_plan.set_defaults(func=cmd_plan)
    p_prov = sub.add_parser("provision", help=_PROVISION_HELP, description=_PROVISION_HELP)
    _add_provision_args(p_prov)
    p_prov.set_defaults(func=cmd_provision)
    p_gen = sub.add_parser("generate", help=_GENERATE_HELP, description=_GENERATE_HELP)
    _add_generate_args(p_gen)
    p_gen.set_defaults(func=cmd_generate)
    p_recal = sub.add_parser("recalibrate", help=_RECALIBRATE_HELP, description=_RECALIBRATE_HELP)
    _add_recalibrate_args(p_recal)
    p_recal.set_defaults(func=cmd_recalibrate)
    p_index = sub.add_parser("index", help=_INDEX_HELP, description=_INDEX_HELP)
    _add_index_args(p_index)
    p_index.set_defaults(func=cmd_index)
    p_search = sub.add_parser("search", help=_SEARCH_HELP, description=_SEARCH_HELP)
    _add_search_args(p_search)
    p_search.set_defaults(func=cmd_search)
    p_agent = sub.add_parser("agent", help=_AGENT_HELP, description=_AGENT_HELP)
    _add_agent_args(p_agent)
    p_agent.set_defaults(func=cmd_agent)
    p_chat = sub.add_parser("chat", help=_CHAT_HELP, description=_CHAT_HELP)
    _add_chat_args(p_chat)
    p_chat.set_defaults(func=cmd_chat)
    p_serve = sub.add_parser("serve", help=_SERVE_HELP, description=_SERVE_HELP)
    _add_serve_args(p_serve)
    p_serve.set_defaults(func=cmd_serve)
    p_tune = sub.add_parser("tune", help=_TUNE_HELP, description=_TUNE_HELP)
    _add_tune_args(p_tune)
    p_tune.set_defaults(func=cmd_tune)
    return parser


def _default_to_profile(argv: list[str]) -> list[str]:
    """Backward compatibility: if no subcommand is given, assume `profile`."""
    if not argv:
        return ["profile"]
    if argv[0] in ("profile", "calibrate", "plan", "provision", "generate",
                   "recalibrate", "index", "search", "agent", "chat", "serve",
                   "tune", "-h", "--help"):
        return argv
    # First token is a flag (e.g. --json) → it's the old flat `profile` form.
    return ["profile", *argv]


def main(argv: list[str] | None = None) -> int:
    from retrieval.store import InvalidIndexNameError

    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(_default_to_profile(argv))
    try:
        return args.func(args)
    except InvalidIndexNameError as exc:
        print(str(exc), file=sys.stderr)
        return 2


def profile_main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    return main(["profile", *argv])


def calibrate_main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    return main(["calibrate", *argv])


def plan_main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    return main(["plan", *argv])


def provision_main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    return main(["provision", *argv])


def generate_main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    return main(["generate", *argv])


def index_main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    return main(["index", *argv])


def search_main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    return main(["search", *argv])


def agent_main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    return main(["agent", *argv])


def chat_main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    return main(["chat", *argv])


def serve_main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    return main(["serve", *argv])


if __name__ == "__main__":
    raise SystemExit(main())
