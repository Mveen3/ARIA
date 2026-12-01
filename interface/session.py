"""AriaSession — the shared core behind the web UI and the terminal.

It boots the whole stack once (setup state → plans → device → model → retrieval →
tools → orchestrator), holds the conversation, and serves turns to whichever
front-end asked.

Two things here are worth reading closely.

**Turns run on a worker thread.** The reason is approvals. When the model
proposes a command that changes the machine, the tool layer has to stop, show the
user the exact command, and wait for an answer — but it is called from deep
inside the orchestrator's generator, which the front-end is itself blocked on. A
callback that blocked there would deadlock: the event asking for approval could
never reach the user. So the orchestrator runs on its own thread and publishes
events through a queue; the approval callback puts a request on that queue and
waits, and the front-end answers it from a completely different thread.

**The memory watchdog supervises live turns.** Before each turn the session
samples real available memory and escalates: trim the conversation, evict the
prefix-KV cache, or refuse the turn and say why.
"""

from __future__ import annotations

import platform
import queue
import threading
import uuid
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

from calibration import calibrate_host
from inference.engine import InferenceEngine
from inference.gateway import ContextOverflowError
from orchestration.executor import Executor
from orchestration.orchestrator import Orchestrator
from orchestration.safety import Action, Verdict
from orchestration.tools import ToolRegistry, approval_summary
from profiler import profile_host
from resource_manager.config import default_config
from resource_manager.planner import plan_provisioning, plan_session
from resource_manager.watchdog import MemoryWatchdog, WatchdogAction
from runtime import paths
from runtime.state import DeviceChoice, SetupState, load_state

# Keep the conversation bounded so it cannot outgrow the planned context window.
# Expressed as a fraction of the context — no absolute constant.
_HISTORY_CONTEXT_FRACTION = 0.35
_CHARS_PER_TOKEN = 3.5          # rough, stable proxy used consistently

# How long an approval request waits before it is treated as a refusal. Long
# enough to read a command and think about it; short enough that a closed browser
# tab does not pin a worker thread forever.
_APPROVAL_TIMEOUT_S = 600


class SessionBusyError(RuntimeError):
    """Raised when a turn is requested while another is in flight."""


class SetupRequiredError(RuntimeError):
    """Raised when ARIA has not been set up on this machine yet."""


class _PendingApproval:
    def __init__(self, request: dict):
        self.request = request
        self.event = threading.Event()
        self.approved = False

    def resolve(self, approved: bool) -> None:
        self.approved = approved
        self.event.set()


class AriaSession:
    def __init__(
        self,
        *,
        index_name: str | None = None,
        workspace: str | Path | None = None,
        max_steps: int = 8,
        allow_exec: bool | None = None,
        allow_write: bool | None = None,
        ground: bool = True,
        offline: bool = False,
        require_setup: bool = True,
        refresh_index: bool = True,
        refresh_progress=lambda msg: None,
    ):
        self._lock = threading.Lock()
        self._busy = False
        self._turn_cancelled = threading.Event()
        self.history: list[tuple[str, str]] = []
        self._pending: dict[str, _PendingApproval] = {}
        self._pending_lock = threading.Lock()
        self._events: queue.Queue | None = None

        self.state: SetupState | None = load_state()
        if require_setup and (self.state is None or not self.state.complete):
            raise SetupRequiredError(
                "ARIA has not been set up on this machine yet. Run:  python cli.py setup")

        self.profile = profile_host(run_bandwidth_probe=False)
        self.record = calibrate_host(profile=self.profile, run_sustained_load=False)
        self.config = default_config().with_overrides(allow_web_access=not offline)

        index_name = index_name or (self.state.index.name if self.state else "machine")
        self.index_name = index_name

        self.session_plan = self._plan_for_available_models()
        self.provisioning_plan = plan_provisioning(profile=self.profile, record=self.record)

        # Inference, on the device setup selected.
        self.engine = InferenceEngine(self.session_plan)
        try:
            self.metadata = self.engine.load()
        except (MemoryError, OSError, ValueError, RuntimeError) as exc:
            from inference.registry import IntegrityError, NotProvisionedError

            if self.session_plan.routing.device_kind == "cpu" or isinstance(exc, (IntegrityError, NotProvisionedError)):
                raise
            self.engine.close()
            reason = f"GPU model load failed ({type(exc).__name__}). Using the CPU."
            cpu_state = replace(self.state or SetupState(), device=DeviceChoice(note=reason),
                                model_tier=self.session_plan.generation.tier)
            self.session_plan = self._plan_for_available_models(cpu_state)
            self.engine = InferenceEngine(self.session_plan)
            self.metadata = self.engine.load()
        features = self.session_plan.features
        if features.speculative_decoding and self.engine.gateway.speculative_stats is None:
            features = replace(features, speculative_decoding=False, reasons={
                **features.reasons, "speculative_decoding": "No compatible draft loaded for this session."})
        if features.reranking:
            from inference.manifest import entry_for_reranker
            from inference.registry import ModelRegistry

            entry = entry_for_reranker(self.config.reranker_model_id)
            if not entry or not ModelRegistry().local_path(entry).is_file():
                features = replace(features, reranking=False, reasons={
                    **features.reasons, "reranking": "Cross-encoder unavailable. Using index scores."})
        self.session_plan = replace(self.session_plan, features=features)

        # Bring the index up to date with the machine as it is right now, then
        # build the retriever on the result. Order matters: the retriever loads
        # chunks and vectors into memory at construction, so refreshing after it
        # would leave this session serving the stale copy for its whole life.
        self.index_refresh = (self._refresh_index(index_name, refresh_progress)
                              if refresh_index else {})

        # Retrieval, plus the optional strategies the plan enabled.
        self.retriever = self._build_retriever(index_name)

        features = self.session_plan.features
        self.executor = Executor(workspace or paths.workspace_dir())
        self.tools = ToolRegistry(
            executor=self.executor,
            retriever=self.retriever,
            approve=self._request_approval,
            allow_exec=features.code_execution if allow_exec is None else allow_exec,
            allow_write=self.config.allow_file_writes if allow_write is None else allow_write,
            allow_web=features.web_access,
            search_roots=list(self._search_roots()),
        )

        self.orchestrator = Orchestrator(
            self.engine.gateway, self.tools, retriever=self.retriever,
            max_steps=max_steps, ground_with_retrieval=ground,
            host_facts=self._host_facts(),
            context_length=self.session_plan.context.context_length)

        # Baseline the watchdog *after* everything is resident. Measured against
        # the planning snapshot it would see ARIA's own model and index as a
        # catastrophic memory drop and start refusing turns.
        self.watchdog = MemoryWatchdog(
            self.session_plan.budget, baseline_available=_available_bytes())
        self.last_watchdog: dict[str, Any] | None = None

    # ----------------------------------------------------------------- turns
    def ask_stream(self, query: str) -> Iterator[dict]:
        yield from self._turn_events(query)

    def _turn_events(self, query: str, completed=None) -> Iterator[dict]:
        """Run one turn, yielding events. Thread-safe: one turn at a time.

        The orchestrator runs on a worker thread so that an approval request can
        reach the caller while the tool that raised it is still waiting.
        """
        with self._lock:
            if self._busy:
                raise SessionBusyError("A turn is already in flight; cancel it first.")
            self._busy = True
            self._turn_cancelled.clear()

        events: queue.Queue = queue.Queue()
        self._events = events
        done = object()

        def worker() -> None:
            try:
                for event in self._supervised_turn(query):
                    events.put(event)
            except ContextOverflowError as exc:
                # Recoverable and self-inflicted: drop the conversation so the
                # next question starts clean, and say so in plain language.
                self.history.clear()
                events.put({"type": "error", "message": (
                    f"{exc} The conversation history has been cleared.")})
            except Exception as exc:                    # never lose the thread silently
                events.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            finally:
                events.put(done)

        thread = threading.Thread(target=worker, name="aria-turn", daemon=True)
        thread.start()
        try:
            while True:
                event = events.get()
                if event is done:
                    if completed is not None:
                        try:
                            completed.append(self.orchestrator.last_result)
                        except RuntimeError:
                            pass
                    break
                yield event
        finally:
            if thread.is_alive():
                self.cancel()
            # The native model belongs to this worker until it actually exits.
            thread.join()
            with self._lock:
                self._events = None
                self._busy = False

    def ask(self, query: str) -> dict:
        completed, grounded = [], []
        error = ""
        for event in self._turn_events(query, completed):
            if event["type"] == "error":
                error = event["message"]
            elif event["type"] == "grounding":
                grounded.append(event["sources"])
        if error or not completed:
            return {"answer": "", "stopped_reason": "aborted" if error else "incomplete",
                    "task_profile": "", "steps": [], "grounded_on": grounded,
                    "error": error or "The turn did not finish."}
        result = completed[0]
        return {
            "answer": result.answer,
            "stopped_reason": result.stopped_reason,
            "task_profile": result.task_profile,
            "steps": [
                {"kind": s.kind, "tool": s.tool_name, "args": s.tool_args,
                 "observation": s.observation}
                for s in result.steps
            ],
            "grounded_on": grounded,
        }

    def _supervised_turn(self, query: str) -> Iterator[dict]:
        decision = self._assess_memory()
        if decision is not None:
            self.last_watchdog = {"action": decision.action.value, "reason": decision.reason}
            if decision.action == WatchdogAction.TRIM_CONTEXT:
                dropped = self._trim_history(aggressive=False)
                yield {"type": "watchdog", "action": "trim_context",
                       "reason": decision.reason, "dropped_turns": dropped}
            elif decision.action == WatchdogAction.EVICT_KV:
                cache = self.engine.gateway.prefix_cache
                if cache:
                    cache.evict_all()
                dropped = self._trim_history(aggressive=True)
                yield {"type": "watchdog", "action": "evict_kv",
                       "reason": decision.reason, "dropped_turns": dropped}
            elif decision.action == WatchdogAction.REPLAN:
                # Re-planning is a correction, not a failure. Reclaim what we can,
                # re-baseline against the new steady state, and answer the
                # question. Refusing the turn here instead makes the assistant
                # unusable after a handful of messages.
                cache = self.engine.gateway.prefix_cache
                if cache:
                    cache.evict_all()
                dropped = self._trim_history(aggressive=True)
                available = _available_bytes()
                if self.watchdog.critically_low(available):
                    yield {"type": "error", "message": "Free memory is still critically low after reclaiming caches. Close an application and retry."}
                    return
                self.watchdog.rebaseline(available)
                yield {"type": "watchdog", "action": "replan",
                       "reason": decision.reason, "dropped_turns": dropped}
            elif decision.action == WatchdogAction.ABORT_TURN:
                yield {"type": "watchdog", "action": decision.action.value,
                       "reason": decision.reason}
                yield {"type": "error",
                       "message": ("Not enough free memory to answer safely: "
                                   f"{decision.reason} Close something and try "
                                   "again — the conversation is still here.")}
                return

        self._trim_history_to_budget()

        answer = ""
        for event in self.orchestrator.run_stream(query, history=list(self.history)):
            if event["type"] == "final":
                answer = event["answer"]
            yield event
        try:
            result = self.orchestrator.last_result
        except RuntimeError:
            return
        if result.stopped_reason != "cancelled":
            self.history.append((query, answer or result.answer))

    def cancel(self) -> None:
        self._turn_cancelled.set()
        self._deny_all_pending()
        self.orchestrator.cancel()

    def reset(self) -> None:
        """Clear conversation state (keeps the loaded model)."""
        with self._lock:
            if self._busy:
                raise SessionBusyError("Wait for the current turn to finish before resetting.")
            self.history.clear()

    # -------------------------------------------------------------- approvals
    def _request_approval(self, action: Action, verdict: Verdict) -> bool:
        """Publish an approval request and block this turn until it is answered.

        Runs on the worker thread. The front-end answers from another thread via
        :meth:`resolve_approval`; a silent front-end is a refusal, not a hang.
        """
        events = self._events
        if events is None:
            return False
        request_id = uuid.uuid4().hex[:12]
        payload = approval_summary(action, verdict)
        payload["id"] = request_id
        pending = _PendingApproval(payload)
        with self._pending_lock:
            if self._turn_cancelled.is_set():
                return False
            self._pending[request_id] = pending
        events.put({"type": "approval_request", **payload})
        answered = pending.event.wait(timeout=_APPROVAL_TIMEOUT_S)
        with self._pending_lock:
            self._pending.pop(request_id, None)
        approved = bool(answered and pending.approved)
        events.put({"type": "approval_resolved", "id": request_id, "approved": approved,
                    "timed_out": not answered})
        return approved

    def resolve_approval(self, request_id: str, approved: bool) -> bool:
        """Answer a pending approval. Returns False if there was nothing to answer."""
        with self._pending_lock:
            pending = self._pending.get(request_id)
            if pending is None or pending.event.is_set():
                return False
            pending.resolve(approved)
            return True

    def pending_approvals(self) -> list[dict]:
        with self._pending_lock:
            return [p.request for p in self._pending.values()]

    def _deny_all_pending(self) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
        for item in pending:
            item.resolve(False)

    # ------------------------------------------------------------ watchdog
    def _assess_memory(self):
        available = _available_bytes()
        if not available:
            return None
        decision = self.watchdog.assess(available)
        return decision if decision.action != WatchdogAction.NONE else None

    def _trim_history(self, *, aggressive: bool) -> int:
        keep = 0 if aggressive else max(1, len(self.history) // 2)
        dropped = len(self.history) - keep
        if dropped > 0:
            self.history = self.history[-keep:] if keep else []
        return max(0, dropped)

    def _trim_history_to_budget(self) -> None:
        """Keep the conversation within a fraction of the planned context."""
        budget_chars = int(self.session_plan.context.context_length
                           * _HISTORY_CONTEXT_FRACTION * _CHARS_PER_TOKEN)
        total = 0
        kept: list[tuple[str, str]] = []
        for user, assistant in reversed(self.history):
            total += len(user) + len(assistant)
            if total > budget_chars:
                break
            kept.append((user, assistant))
        self.history = list(reversed(kept))

    # ---------------------------------------------------------------- plan
    def _plan_for_available_models(self, setup_state=None):
        """Choose a provisioned tier that fits the current memory budget."""
        from inference.manifest import GENERATION_MODELS
        from inference.registry import ModelRegistry
        from retrieval.store import IndexStore

        setup_state = setup_state or self.state
        has_index = IndexStore(self.index_name).exists()
        plan = plan_session(config=self.config, profile=self.profile, record=self.record,
                            setup_state=setup_state, retrieval_available=has_index)
        registry = ModelRegistry()
        if registry.is_provisioned(plan.generation.tier):
            return plan
        tiers = list(GENERATION_MODELS)
        for tier in reversed(tiers[:tiers.index(plan.generation.tier)]):
            if registry.is_provisioned(tier):
                return plan_session(config=self.config, profile=self.profile, record=self.record,
                                    retrieval_available=has_index, setup_state=setup_state, max_tier=tier)
        return plan

    # ------------------------------------------------------------- context
    def _search_roots(self) -> tuple[str, ...]:
        if self.state and self.state.index.roots:
            return self.state.index.roots
        return (str(Path.home()),)

    def _host_facts(self) -> str:
        """A few lines of ground truth about the machine, for the system prompt."""
        cpu = self.profile.cpu
        memory = self.profile.memory
        lines = [
            f"- OS: {_os_pretty_name()} (kernel {platform.release()})",
            f"- Hostname: {platform.node()}",
            f"- CPU: {cpu.model} ({cpu.physical_cores} cores / {cpu.logical_cores} threads)",
            f"- RAM: {memory.total_bytes / 2**30:.1f} GiB",
        ]
        gpus = [g for g in self.profile.all_gpus]
        if gpus:
            lines.append("- GPU: " + ", ".join(
                f"{g.model or g.vendor}"
                + (f" ({g.vram_total_bytes / 2**30:.0f} GiB VRAM)"
                   if g.vram_total_bytes else " (integrated)")
                for g in gpus))
        lines.append(f"- You are running on: {self.session_plan.routing.generation_device}")
        if self.state and self.state.index.roots:
            lines.append("- Indexed locations: " + ", ".join(self.state.index.roots))
        return "\n".join(lines)

    # ------------------------------------------------------------- status
    def status(self) -> dict:
        """Session Plan, device and feature state, for display."""
        plan, generation = self.session_plan, self.session_plan.generation
        features = plan.features
        return {
            "capability_class": plan.capability_class,
            "provisional_class": self.record.provisional_class_from_profile,
            "model": {
                "tier": generation.tier, "name": self.metadata.name,
                "params_b": generation.params_b,
                "quantized_gib": generation.quantized_gib,
                "context_length": plan.context.context_length,
                "context_ceiling": self.metadata.context_ceiling,
                "est_decode_tok_s": generation.est_decode_tok_s,
            },
            "device": {
                "generation": plan.routing.generation_device,
                "kind": plan.routing.device_kind,
                "gpu_layers": plan.routing.gpu_layers,
                "note": plan.routing.note,
            },
            "host": {
                "os": _os_pretty_name(),
                "cpu": self.profile.cpu.model,
                "physical_cores": self.profile.cpu.physical_cores,
                "ram_total_gib": round(self.profile.memory.total_bytes / 2**30, 1),
                "threads": plan.thread_count,
            },
            "budget_gib": {
                "assistant": round(plan.budget.assistant_budget_bytes / 2**30, 2),
                "generation": round(plan.budget.generation_bytes / 2**30, 2),
                "kv_cache": round(plan.budget.kv_cache_bytes / 2**30, 2),
            },
            "features": features.as_dict(),
            "feature_reasons": features.reasons,
            "degraded": plan.degraded,
            "tools": [t.name for t in self.tools.specs()],
            "index": {
                "name": self.index_name if self.retriever else None,
                "roots": list(self._search_roots()),
                "files": self.state.index.files if self.state else 0,
                "chunks": self.state.index.chunks if self.state else 0,
                "refreshed": self.index_refresh,
            },
            "workspace": str(self.executor.workspace),
            "history_turns": len(self.history),
            "last_watchdog": self.last_watchdog,
        }

    def reprovision(self) -> dict:
        """Re-pin the provisioning plan. Indices must be rebuilt by re-running setup."""
        self.provisioning_plan = plan_provisioning(
            profile=self.profile, record=self.record, reprovision=True)
        return {"plan_version": self.provisioning_plan.plan_version,
                "note": "Provisioning plan re-pinned. Re-run setup to rebuild the index."}

    # ------------------------------------------------------------ freshness
    def _refresh_index(self, index_name: str, progress) -> dict[str, Any]:
        """Re-index anything that changed since the last run. Never fatal.

        The index is built once at setup, and the machine keeps moving after
        that — files are written, edited and deleted every day. Without this,
        ARIA's picture of the filesystem would be however old the last `setup`
        was, and it would answer confidently from it.

        This is affordable because the walk stats files rather than reading
        them: unchanged files are recognised in microseconds and never opened,
        so the common case (nothing changed) costs under a second and does not
        even load the embedding model. Only genuinely new or edited files are
        read, chunked and embedded.

        An index that cannot be refreshed is not a reason to refuse to start —
        the stale index still answers most questions, and per-query staleness
        checks catch what it gets wrong.
        """
        from retrieval.embedding import Embedder
        from retrieval.ingest import ingest_paths
        from retrieval.store import IndexStore

        store = IndexStore(index_name)
        roots = list(self._search_roots())
        if not store.exists() or not roots:
            return {}

        routing = self.session_plan.routing
        embedder = Embedder(self.provisioning_plan.embedding_model_id,
                            threads=self.session_plan.thread_count,
                            gpu_layers=routing.encoder_gpu_layers,
                            device_env=routing.device_env)
        try:
            stats = ingest_paths(roots, plan=self.provisioning_plan, store=store,
                                 embedder=embedder, progress=progress)
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            embedder.close()

        # Keep the recorded counts honest; `status` reads them.
        if self.state is not None:
            self.state.index.files = stats.files_seen
            self.state.index.chunks = stats.chunks_total
        return {
            "changed": stats.files_embedded,
            "removed": stats.files_removed,
            "files": stats.files_seen,
            "chunks": stats.chunks_total,
            "seconds": round(stats.seconds, 1),
        }

    # ------------------------------------------------------------ internals
    def _build_retriever(self, index_name: str):
        from retrieval import guard
        from retrieval.embedding import Embedder
        from retrieval.retriever import Retriever
        from retrieval.store import IndexStore

        store = IndexStore(index_name)
        if not store.exists():
            return None
        features = self.session_plan.features
        routing = self.session_plan.routing
        # Encoders share the generation device: their working set is small, and
        # a query embedding on the GPU is the difference between a retrieval that
        # feels instant and one that does not.
        from resource_manager.features import expansion_tokens

        encoder_layers = routing.encoder_gpu_layers
        speed = self.session_plan.generation.est_decode_tok_s
        candidates = min(self.config.retrieval_candidates,
                         max(self.config.final_chunk_count, self.session_plan.thread_count * (6 if encoder_layers else 2)))
        try:
            return Retriever(
                store, self.provisioning_plan,
                embedder=Embedder(self.provisioning_plan.embedding_model_id,
                                  threads=self.session_plan.thread_count,
                                  gpu_layers=encoder_layers,
                                  device_env=routing.device_env),
                rerank_enabled=features.reranking,
                candidates=candidates, threads=self.session_plan.thread_count,
                expansion_tokens=expansion_tokens(speed),
                final_k=self.config.final_chunk_count, rrf_k=self.config.rrf_k,
                hyde_enabled=features.hyde, multi_hop_enabled=features.multi_hop,
                gateway=self.engine.gateway,
                reranker_model_id=self.config.reranker_model_id,
                reranker_gpu_layers=encoder_layers,
                device_env=routing.device_env)
        except guard.IndexIncompatibleError:
            return None

    def close(self) -> None:
        self.orchestrator.close()
        if self.retriever:
            self.retriever.close()
        self.engine.close()


def _available_bytes() -> int:
    """Free RAM right now, or 0 if it cannot be read."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return 0


def _os_pretty_name() -> str:
    """The distribution's own name for itself, from /etc/os-release."""
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return platform.platform()
