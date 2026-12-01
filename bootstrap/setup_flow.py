"""Setup — the one-time preparation pass.

One pass that leaves the machine ready: profile it, measure it, decide what it
can run, fetch that, index the user's files, and benchmark the optional features
against the CPU baseline. Every decision lands in ``data/setup.json`` so a session
starts instantly and never re-derives any of it.

Two deliberate properties:

**Questions come first, work comes second.** The three genuine choices (what to
index, how to trade quality against speed, whether to fetch the reranker) are
asked up front as numbered menus. After that the run is unattended.

**Sizing comes from installed hardware, not from a snapshot.** Total RAM, total
VRAM and core count are constants; free RAM and free VRAM are readings taken
while the user happened to have a browser open. Sizing from the readings makes
setup non-reproducible — the same machine picked a 1.5B model one run and a 3B
the next — and worse, it produces a configuration that fits at setup time and
overflows later. So every capacity decision uses installed totals minus a fixed
reserve, and the user does not have to sit on their hands while setup runs.

**Measurement verifies; it does not size.** Stage 4 measures the model actually
running on the selected device (best of several runs, since interference can
only make a sample slower) and steps down a tier if the machine cannot keep up.
Stage 6 re-checks the GPU against the CPU. Nothing is enabled because it sounded
fast.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from calibration import calibrate_host
from calibration.cache import profile_fingerprint
from inference.manifest import entry_for_reranker, entry_for_tier
from inference.registry import IntegrityError, ModelRegistry
from profiler import profile_host
from profiler.accelerator import survey_accelerators
from resource_manager.config import default_config
from resource_manager.planner import plan_provisioning, plan_session
from runtime import paths
from runtime.console import Console
from runtime.state import DeviceChoice, IndexChoice, SetupState, load_state, save_state

from .menus import Option, ask_paths, choose

GIB = 1024 ** 3
TOTAL_STAGES = 6

# Order the tiers so "one bigger" and "one smaller" are well defined.
_TIER_ORDER = ["XS", "S", "M", "L", "XL"]


# --------------------------------------------------------------------------- #
# Questions                                                                   #
# --------------------------------------------------------------------------- #
def _scope_options() -> list[Option]:
    home = Path.home()
    return [
        Option("home", "Everything in my home folder, plus system configuration",
               f"{home} and /etc — the broadest context; takes the longest to index"),
        Option("documents", "Documents, Desktop, Downloads and code projects",
               "the folders you work in, skipping the rest of your home folder"),
        Option("project", "Only this ARIA project folder",
               "fastest; useful for trying ARIA out before indexing everything"),
        Option("custom", "Let me choose the folders"),
    ]


def _resolve_scope(console: Console, choice: Option) -> tuple[str, ...]:
    home = Path.home()
    if choice.key == "home":
        roots = [str(home)]
        if Path("/etc").is_dir():
            roots.append("/etc")
        return tuple(roots)
    if choice.key == "documents":
        candidates = ["Documents", "Desktop", "Downloads", "Projects", "Code",
                      "src", "dev", "workspace", "repos"]
        found = [str(home / name) for name in candidates if (home / name).is_dir()]
        return tuple(found or [str(home)])
    if choice.key == "project":
        return (str(paths.PROJECT_ROOT),)
    picked = ask_paths(console, "Which folders should ARIA know about?")
    return picked or (str(paths.PROJECT_ROOT),)


def _ask_questions(console: Console) -> dict[str, str]:
    scope = choose(console, "What should ARIA be able to answer questions about?",
                   _scope_options(), recommended=0)
    model = choose(console, "How should ARIA balance answer quality against speed?", [
        Option("balanced", "Balanced",
               "the largest model that runs comfortably on this machine"),
        Option("fastest", "Fastest replies",
               "a smaller model that fits entirely on the fastest device"),
        Option("capable", "Best answers",
               "the largest model memory allows, even if it replies more slowly"),
    ], recommended=0)
    reranker = choose(console, "Add the cross-encoder that sharpens file search?", [
        Option("yes", "Yes", "418 MB download; noticeably better at finding the right file"),
        Option("no", "No", "search uses the bi-encoder ordering only"),
    ], recommended=0)
    return {"scope": scope.key, "model": model.key, "reranker": reranker.key}


# --------------------------------------------------------------------------- #
# Tier verification                                                           #
# --------------------------------------------------------------------------- #
def _step_down(tier: str) -> str | None:
    """The next smaller tier, or None at the floor."""
    if tier not in _TIER_ORDER:
        return None
    index = _TIER_ORDER.index(tier)
    return _TIER_ORDER[index - 1] if index > 0 else None


# --------------------------------------------------------------------------- #
# Stages                                                                      #
# --------------------------------------------------------------------------- #
def run_setup(console: Console | None = None) -> int:
    console = console or Console()
    console.say("")
    console.say("  ARIA setup — this runs once and takes a few minutes.")
    console.say("  You can keep using the laptop; sizing comes from what is installed,")
    console.say("  not from what happens to be free. A quiet machine still gives the")
    console.say("  most accurate speed measurements.")

    answers = _ask_questions(console)
    console.say("")

    state = load_state() or SetupState()
    state.answers = answers
    registry = ModelRegistry()
    config = default_config()

    # --- 1. hardware -------------------------------------------------------
    with console.step("Hardware", index=1, total=TOTAL_STAGES) as step:
        step.progress("detecting CPU, memory, GPUs and disk…")
        profile = profile_host()
        survey = survey_accelerators()
        state.host_fingerprint = profile_fingerprint(profile)
        step.result(_hardware_summary(profile, survey))
        for device in survey.devices:
            console.detail(f"{device.name}: {device.description} ({device.kind}, "
                           f"{device.free_bytes / GIB:.1f} GiB free)")
        if survey.error:
            console.warn(f"GPU probe: {survey.error}")
    _warn_if_gpu_unreachable(console, profile, survey)

    # --- 2. calibration ----------------------------------------------------
    with console.step("Calibration", index=2, total=TOTAL_STAGES) as step:
        step.progress("measuring sustained throughput (~40s, fans will spin up)…")
        record = calibrate_host(profile=profile, sustained_duration_s=30.0,
                                run_sustained_load=True, refresh=True)
        step.result(_calibration_summary(record))

    # --- 3. plan -----------------------------------------------------------
    with console.step("Resource plan", index=3, total=TOTAL_STAGES) as step:
        # Plan against TOTAL memory, not what happens to be free right now.
        # Which model to download is a decision about the machine and has to be
        # stable: resolved against live free RAM it flips tier between runs — a
        # browser open during setup was enough to fetch a smaller model and pin
        # it forever. Session plans still float with real availability; this one
        # deliberately does not.
        stable_memory = profile.memory.total_bytes
        plan = plan_session(config=config, profile=profile, record=record,
                            accelerator_survey=survey, retrieval_available=True,
                            available_bytes_override=stable_memory,
                            prefer=answers["model"])
        provisioning = plan_provisioning(config=config, profile=profile, record=record)
        state.capability_class = plan.capability_class
        state.model_tier = plan.generation.tier
        state.context_length = plan.context.context_length
        state.threads = plan.thread_count
        state.device = _device_choice(plan, survey)
        step.result(
            f"class {plan.capability_class} · model {plan.generation.tier} "
            f"({plan.generation.params_b:.1f}B) · {plan.context.context_length} ctx · "
            f"{plan.routing.generation_device}")
        console.detail(plan.routing.note)
        for warning in plan.warnings:
            console.detail(warning)

    # --- 4. models ---------------------------------------------------------
    with console.step("Model", index=4, total=TOTAL_STAGES) as step:
        registry.progress_hook = step.progress
        try:
            _provision_models(registry, plan, provisioning, config, answers, step)
        except IntegrityError as exc:
            step.fail("download failed integrity check")
            console.error(str(exc))
            return 2
        step.progress("loading and measuring…")
        measured = _measure_model(plan, record, console)
        record = calibrate_host(profile=profile, run_sustained_load=False)

        # Verify the choice against what the model actually does here. The plan
        # was made from capacity arithmetic; if the machine turns out to be too
        # slow for it, step down and try again rather than leaving the user with
        # a model that answers at reading speed. At most two steps down.
        for _ in range(2):
            floor = _decode_floor(record.finalized_capability_class,
                                  answers["model"])
            verdict = _too_slow(measured, plan.context.context_length, floor)
            if not verdict or not _step_down(plan.generation.tier):
                break
            smaller = _step_down(plan.generation.tier)
            console.detail(f"{plan.generation.tier}: {verdict}; trying {smaller}")
            step.progress(f"{plan.generation.tier} is too slow here — trying {smaller}…")
            plan = plan_session(config=config, profile=profile, record=record,
                                accelerator_survey=survey, retrieval_available=True,
                                available_bytes_override=profile.memory.total_bytes,
                                prefer=answers["model"], max_tier=smaller)
            registry.provision(plan.generation.tier)
            measured = _measure_model(plan, record, console)
            record = calibrate_host(profile=profile, run_sustained_load=False)

        state.model_tier = plan.generation.tier
        state.context_length = plan.context.context_length
        state.device = _device_choice(plan, survey)
        state.device.measured_decode_tok_s = measured[0]
        state.device.measured_prefill_tok_s = measured[1]
        step.result(f"{_tier_name(plan.generation.tier)} on "
                    f"{plan.routing.generation_device} — {measured[0]:.0f} tok/s decode, "
                    f"{measured[1]:.0f} tok/s prefill")

    state.capability_class = record.finalized_capability_class

    # --- 5. index ----------------------------------------------------------
    roots = _resolve_scope(console, next(
        option for option in _scope_options() if option.key == answers["scope"]))
    with console.step("Knowledge index", index=5, total=TOTAL_STAGES) as step:
        stats = _build_index(roots, plan, provisioning, registry, step)
        state.index = IndexChoice(
            name="machine", roots=tuple(roots), files=stats.files_seen,
            chunks=stats.chunks_total,
            indexed_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        step.result(f"{stats.files_seen:,} file{'s' if stats.files_seen != 1 else ''} · {stats.chunks_total:,} chunks "
                    f"from {', '.join(_short(r) for r in roots)}")

    # --- 6. self-tuning ----------------------------------------------------
    with console.step("Self-tuning", index=6, total=TOTAL_STAGES) as step:
        decisions, reasons = _tune(step, console, state)

        # A measured loss on the GPU sends generation back to the CPU. The
        # device preference is a default, and this is the measurement that is
        # allowed to overrule it.
        if decisions.get("gpu_offload") is False and state.device.kind != "cpu":
            console.detail("GPU offload lost its benchmark; recording the CPU as "
                           "the generation device.")
            state.device = DeviceChoice(
                backend="cpu", kind="cpu", name="CPU", gpu_layers=0,
                note=reasons.get("gpu_offload", "measured slower than the CPU here"))

        # Re-resolve the plan now that everything is measured: the class, the
        # context length and the feature set all move once real throughput
        # replaces the roofline estimate. What is saved is the final answer, not
        # the provisional one stage 3 had to work from.
        #
        # Deliberately *without* the setup state: reading it back would cap the
        # context at whatever an intermediate step recorded, and those
        # intermediates were computed from estimates that have since been
        # replaced. The tier is pinned explicitly instead, so only the numbers
        # that improved are allowed to move.
        final = plan_session(config=config, profile=profile, record=record,
                             accelerator_survey=survey, setup_state=state if decisions.get("gpu_offload") is False else None,
                             retrieval_available=True, available_bytes_override=profile.memory.total_bytes,
                             prefer=answers["model"], max_tier=state.model_tier)
        state.capability_class = final.capability_class
        state.context_length = final.context.context_length
        state.threads = final.thread_count
        state.device = _device_choice(final, survey)
        state.device.measured_decode_tok_s = measured[0]
        state.device.measured_prefill_tok_s = measured[1]
        state.features = final.features.as_dict()
        state.features["gpu_offload"] = state.device.kind != "cpu"
        state.feature_reasons = {**reasons, **final.features.reasons}
        if answers.get("reranker") == "no":
            state.features["reranking"] = False
            state.feature_reasons["reranking"] = "Cross-encoder declined during setup."
        enabled = [name for name, on in state.features.items() if on]
        step.result("enabled: " + (", ".join(enabled) if enabled else "core features only"))

    state.complete = True
    state.mark_stage("all")
    save_state(state)

    _print_summary(console, state)
    return 0


# --------------------------------------------------------------------------- #
# Stage helpers                                                               #
# --------------------------------------------------------------------------- #
def _gpu_label(gpu) -> str:
    """A readable model name out of a raw PCI description.

    ``lspci`` produces two shapes. In "<Vendor> Corporation <Chip> [Model Name]
    (rev a1)" the useful part is bracketed; in "<Vendor>, Inc. [Vendor/Tag]
    ModelName (rev ca)" the bracket is only a vendor tag and the model follows
    it. A vendor tag carries no model number, which is how the two are told
    apart.
    """
    raw = re.sub(r"\s*\(rev [^)]*\)", "", gpu.model or gpu.vendor or "GPU").strip()
    bracketed = re.search(r"\[([^\]]+)\]", raw)
    if not bracketed:
        return raw
    inner, tail = bracketed.group(1).strip(), raw.split("]")[-1].strip()
    # A vendor tag has no model number in it; prefer whatever follows.
    if tail and not re.search(r"\d", inner):
        return tail
    return inner


def _warn_if_gpu_unreachable(console, profile, survey) -> None:
    """Say so when the machine has a GPU the inference backend cannot reach.

    Device preference is dGPU -> iGPU -> CPU, but it can only choose between the
    devices llama.cpp registered. A CPU-only wheel registers none, so a laptop
    with a discrete card silently runs on the CPU at roughly a fifth of the
    speed, and nothing about the result says why. The hardware profiler reads
    the GPU from sysfs regardless of what any backend can drive, so comparing
    the two is what turns a silent downgrade into an actionable message.
    """
    if survey.backend_supports_offload:
        return
    physical = [g for g in profile.all_gpus if (g.model or g.vendor)]
    if not physical:
        return                      # genuinely CPU-only machine; nothing to say
    # Name the discrete card first when there is one — it is the whole reason
    # this message is worth printing.
    physical.sort(key=lambda g: 0 if g.vram_total_bytes else 1)
    names = ", ".join(_gpu_label(g) for g in physical)
    console.warn(
        f"This machine has a GPU ({names}) but the installed llama-cpp-python "
        "cannot use it, so ARIA will run on the CPU — several times slower.\n"
        "  To fix it, install a GPU build and re-run setup:\n"
        "    Vulkan (any vendor)  see README.md, 'Installing a GPU build'\n"
        "    CUDA (NVIDIA only)   pip install llama-cpp-python --force-reinstall "
        "--no-deps \\\n"
        "                           --extra-index-url "
        "https://abetlen.github.io/llama-cpp-python/whl/cu124")


def _hardware_summary(profile, survey) -> str:
    cpu = profile.cpu
    parts = [(f"{cpu.model.split('with')[0].strip()} · "
              f"{cpu.physical_cores}C/{cpu.logical_cores}T · "
              f"{profile.memory.total_bytes / GIB:.1f} GiB RAM")]
    for device in survey.gpus:
        label = "dGPU" if device.kind == "discrete" else "iGPU"
        parts.append(f"{label} {device.description.split('(')[0].strip()} "
                     f"({device.total_bytes / GIB:.1f} GiB)")
    return " · ".join(parts)


def _calibration_summary(record) -> str:
    load = record.sustained_load
    bandwidth = record.bandwidth
    bits = []
    if bandwidth.sustained_gib_per_s:
        bits.append(f"{bandwidth.sustained_gib_per_s:.0f} GiB/s memory")
    if load.sustained_to_peak_ratio:
        bits.append(f"{load.sustained_to_peak_ratio:.0%} sustained/peak")
    if load.throttling_observed:
        bits.append("thermal throttling seen")
    return " · ".join(bits) or "measured"


def _device_choice(plan, survey) -> DeviceChoice:
    routing = plan.routing
    if routing.device_kind == "cpu":
        return DeviceChoice(backend="cpu", kind="cpu", name="CPU", gpu_layers=0,
                            note=routing.note)
    backend = next(iter(routing.device_env), "")
    index = int(next(iter(routing.device_env.values()), 0) or 0)
    device = next((d for d in survey.gpus if d.device_index == index), None)
    return DeviceChoice(
        backend="vulkan" if "VK" in backend else ("cuda" if "CUDA" in backend else "gpu"),
        kind=routing.device_kind,
        name=routing.generation_device,
        device_index=index,
        visible_env=dict(routing.device_env),
        vram_total_bytes=device.total_bytes if device else 0,
        vram_free_bytes=device.free_bytes if device else 0,
        gpu_layers=routing.gpu_layers,
        kv_budget_bytes=routing.kv_budget_bytes,
        encoders_on_device=bool(routing.encoder_gpu_layers),
        note=routing.note,
    )


def _provision_models(registry, plan, provisioning, config, answers, step) -> None:
    """Fetch everything this configuration needs, verifying each hash."""
    tier = plan.generation.tier
    entry = entry_for_tier(tier)
    if entry and not registry.is_provisioned(tier):
        step.progress(f"downloading {entry.filename} ({entry.size_bytes / GIB:.1f} GiB)…")
    registry.provision(tier)

    if not registry.is_embedding_provisioned(provisioning.embedding_model_id):
        step.progress("downloading the embedding model…")
    registry.provision_embedding(provisioning.embedding_model_id)

    if answers.get("reranker") == "yes":
        reranker = entry_for_reranker(config.reranker_model_id)
        if reranker and not registry.is_reranker_provisioned(config.reranker_model_id):
            step.progress(f"downloading {reranker.filename} "
                          f"({reranker.size_bytes / 2**20:.0f} MB)…")
        registry.provision_reranker(config.reranker_model_id)

    # Keep a small verified fallback available for later sessions with less
    # free RAM. The same artifact can also serve as a speculative draft.
    if tier != "XS":
        draft = entry_for_tier("XS")
        if draft and not registry.is_provisioned("XS"):
            step.progress("downloading the small fallback model…")
        try:
            registry.provision("XS")
        except Exception as exc:      # optional: absence just disables the feature
            console_detail = getattr(step, "progress", None)
            if console_detail:
                console_detail(f"small fallback unavailable ({exc}); "
                               "speculative decoding will stay off")


# A user who asked for the best answers accepted a slower one. This is the floor
# below which any answer is unusable regardless of what they asked for — roughly
# the speed at which text arrives slower than it can be read.
_USABLE_DECODE_FLOOR = 4.0


# A model whose prompt takes longer than this to process is not slow, it is
# unusable: ARIA's own prompt is a few thousand tokens before the user has said
# anything, so a low prefill rate means every question begins with a stall.
_MAX_ACCEPTABLE_TTFT_S = 20.0


def _too_slow(measured: tuple[float, float], context_length: int,
              decode_floor: float) -> str:
    """Why this model is unusable here, or "" if it is fine.

    Decode rate alone was not enough. A 7B model split across GPU and CPU
    measured 8 tok/s decode — above the floor for "best answers" — with 78 tok/s
    prefill, which is nearly a minute of silence before the first token of every
    answer. Both halves have to clear a bar.
    """
    decode, prefill = measured
    if decode < decode_floor:
        return f"decode {decode:.0f} tok/s is below the {decode_floor:.0f} tok/s target"
    if prefill > 0:
        ttft = context_length / prefill
        if ttft > _MAX_ACCEPTABLE_TTFT_S:
            return (f"prefill {prefill:.0f} tok/s means about {ttft:.0f}s before the "
                    "first token on a full prompt")
    return ""


def _decode_floor(capability_class: str, preference: str = "balanced") -> float:
    """The decode rate below which setup should step down a tier.

    For "best answers" this is deliberately low: the user was told the larger
    model would reply more slowly and chose it anyway, so enforcing the class
    target here would silently overrule them.
    """
    if preference == "capable":
        return _USABLE_DECODE_FLOOR

    from calibration.slo import slo_for

    slo = slo_for(capability_class)
    return slo.decode_min_tok_s if slo else 0.0


def _measure_model(plan, record, console) -> tuple[float, float]:
    """Load the model on the selected device and measure what it really does."""
    from inference.engine import InferenceEngine
    from inference.recalibrate import measure_throughput, recalibrate_and_cache

    from dataclasses import replace

    engine = InferenceEngine(replace(plan, features=replace(plan.features, speculative_decoding=False)))
    engine.load()
    try:
        stats = measure_throughput(engine.gateway, max_tokens=64)
        recalibrate_and_cache(record, plan.generation.tier, stats,
                              device_label=plan.routing.generation_device)
    finally:
        engine.close()
    console.detail(f"measured decode {stats.decode_tok_s} tok/s, "
                   f"prefill {stats.prefill_tok_s} tok/s")
    return float(stats.decode_tok_s or 0.0), float(stats.prefill_tok_s or 0.0)


def _build_index(roots, plan, provisioning, registry, step):
    from retrieval.embedding import Embedder
    from retrieval.ingest import ingest_paths
    from retrieval.store import IndexStore

    # Indexing runs before the generation model is resident, so the embedder may
    # use the GPU even when a chat session would keep it on the CPU.
    encoder_layers = plan.routing.encoder_gpu_layers
    embedder = Embedder(provisioning.embedding_model_id, registry=registry,
                        threads=plan.thread_count, gpu_layers=encoder_layers,
                        device_env=plan.routing.device_env)
    embedder.load()
    store = IndexStore("machine")
    try:
        return ingest_paths([str(r) for r in roots], plan=provisioning, store=store,
                            embedder=embedder, progress=step.progress)
    finally:
        embedder.close()


def _tune(step, console, state) -> tuple[dict[str, bool], dict[str, str]]:
    """Benchmark the optional features and keep only the ones that win here."""
    from benchmark import run_tuning

    try:
        report = run_tuning(index_name="machine", log=step.progress, state=state)
    except Exception as exc:
        console.detail(f"self-tuning skipped: {type(exc).__name__}: {exc}")
        return {}, {}
    decisions = report.decisions()
    reasons = {result.name: result.reason for result in report.results}
    for result in report.results:
        console.detail(f"{result.name}: {'on' if result.enabled else 'off'} — {result.reason}")
    return decisions, reasons


# --------------------------------------------------------------------------- #
# Summary                                                                     #
# --------------------------------------------------------------------------- #
def _print_summary(console: Console, state: SetupState) -> None:
    device = state.device
    console.say("")
    console.say("  ARIA is ready.")
    console.say(f"    model     {_tier_name(state.model_tier)} · "
                f"{state.context_length} token context")
    speed = (f" · {device.measured_decode_tok_s:.0f} tok/s"
             if device.measured_decode_tok_s else "")
    console.say(f"    running   {device.name}{speed}")
    console.say(f"    knows     {state.index.files:,} file{'s' if state.index.files != 1 else ''} "
                f"({', '.join(_short(r) for r in state.index.roots)})")
    enabled = [name for name, on in state.features.items() if on]
    if enabled:
        console.say(f"    extras    {', '.join(enabled)}")
    console.say("")
    console.say("  Start it with:  python cli.py run")
    console.say("")


def _tier_name(tier: str) -> str:
    entry = entry_for_tier(tier)
    return entry.filename.replace(".gguf", "") if entry else tier


def _short(path: str) -> str:
    home = str(Path.home())
    return path.replace(home, "~") if path.startswith(home) else path
