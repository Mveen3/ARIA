"""AriaSession — the shared core behind every front-end (Architecture §27).

"Three interchangeable local front-ends over the same Orchestrator core." This is
that core: it boots the whole stack once (profile → calibration → plans → model →
retrieval → sandbox → tools → orchestrator), keeps conversation state, and serves
turns to whichever front-end asked.

It is also where the **Memory Watchdog** (§17) finally supervises a *live* turn,
which Phase 3 built and Phase 6 left unwired: before each turn the session samples
real available memory and escalates — trim conversation context, evict the
Prefix-KV cache, or refuse the turn and ask for a re-plan — exactly the §17 ladder.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from calibration import calibrate_host
from inference.engine import InferenceEngine
from orchestration.orchestrator import Orchestrator
from orchestration.sandbox import Sandbox
from orchestration.tools import ToolRegistry
from profiler import profile_host
from resource_manager.config import default_config
from resource_manager.planner import plan_provisioning, plan_session
from resource_manager.watchdog import MemoryWatchdog, WatchdogAction

# Keep the conversation bounded so it cannot outgrow the planned context window.
# Expressed as a fraction of the context, resolved against the plan — no absolute
# constant (§4 fractional allocation).
_HISTORY_CONTEXT_FRACTION = 0.35
_CHARS_PER_TOKEN = 3.5          # rough, stable proxy used consistently


class SessionBusyError(RuntimeError):
    """Raised when a turn is requested while another is in flight."""


class AriaSession:
    def __init__(
        self,
        *,
        index_name: str = "aria",
        workspace: str | Path = "workspace",
        max_steps: int = 6,
        allow_exec: bool = True,
        allow_write: bool = True,
        ground: bool = True,
    ):
        self._lock = threading.Lock()
        self._busy = False
        self.history: list[tuple[str, str]] = []

        self.profile = profile_host()
        self.record = calibrate_host(profile=self.profile, run_sustained_load=False)
        self.session_plan = plan_session(profile=self.profile, record=self.record)
        self.provisioning_plan = plan_provisioning(profile=self.profile, record=self.record)
        self.config = default_config()

        # Inference (Phase 4) under the Session Plan.
        self.engine = InferenceEngine(self.session_plan)
        self.metadata = self.engine.load()

        # Retrieval (Phase 5) + its optional strategies (Phase 8), if an index
        # exists. The gateway is handed over so HyDE / multi-hop can use the model.
        self.retriever = self._build_retriever(index_name)
        self.index_name = index_name

        # Sandbox + tools (Phase 6). Reads: project + indexed folders.
        read_roots = [str(Path.cwd())] + list(self.config.indexed_folders)
        self.sandbox = Sandbox(workspace, read_roots, network=self.config.sandbox_network)
        self.tools = ToolRegistry(
            sandbox=self.sandbox, read_roots=read_roots, retriever=self.retriever,
            allow_exec=allow_exec, allow_write=allow_write)

        self.orchestrator = Orchestrator(
            self.engine.gateway, self.tools, retriever=self.retriever,
            max_steps=max_steps, ground_with_retrieval=ground)

        # §17 — the watchdog now supervises live turns.
        self.watchdog = MemoryWatchdog(self.session_plan.budget)
        self.last_watchdog: dict[str, Any] | None = None

    # ----------------------------------------------------------------- turns
    def ask_stream(self, query: str) -> Iterator[dict]:
        """Run one turn, yielding orchestrator events. Thread-safe: one at a time."""
        with self._lock:
            if self._busy:
                raise SessionBusyError("A turn is already in flight; cancel it first.")
            self._busy = True
        try:
            for ev in self._supervised_turn(query):
                yield ev
        finally:
            self._busy = False

    def ask(self, query: str) -> dict:
        answer_events = list(self.ask_stream(query))
        # A turn can end without a result (watchdog refusal, cancellation). Report
        # that honestly instead of surfacing the previous turn's answer.
        errors = [e for e in answer_events if e["type"] == "error"]
        if errors:
            return {"answer": "", "stopped_reason": "aborted", "task_profile": "",
                    "steps": [], "grounded_on": [], "error": errors[-1]["message"]}
        try:
            result = self.orchestrator.last_result
        except RuntimeError as exc:
            return {"answer": "", "stopped_reason": "incomplete", "task_profile": "",
                    "steps": [], "grounded_on": [], "error": str(exc)}
        return {
            "answer": result.answer,
            "stopped_reason": result.stopped_reason,
            "task_profile": result.task_profile,
            "steps": [
                {"kind": s.kind, "tool": s.tool_name, "args": s.tool_args,
                 "observation": s.observation}
                for s in result.steps
            ],
            "grounded_on": [e["sources"] for e in answer_events if e["type"] == "grounding"],
        }

    def _supervised_turn(self, query: str) -> Iterator[dict]:
        # --- §17 memory watchdog, before the turn ---------------------------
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
            elif decision.action in (WatchdogAction.ABORT_TURN, WatchdogAction.REPLAN):
                yield {"type": "watchdog", "action": decision.action.value,
                       "reason": decision.reason}
                yield {"type": "error",
                       "message": ("Not enough free memory to run this turn safely: "
                                   f"{decision.reason} Free some memory, or restart "
                                   "ARIA to re-plan against current totals.")}
                return

        self._trim_history_to_budget()

        answer = ""
        for ev in self.orchestrator.run_stream(query, history=list(self.history)):
            if ev["type"] == "final":
                answer = ev["answer"]
            yield ev
        # Only record a turn that actually completed; a cancelled or aborted turn
        # must not enter the conversation history as if it had been answered.
        try:
            result = self.orchestrator.last_result
        except RuntimeError:
            return
        if result.stopped_reason != "cancelled":
            self.history.append((query, answer or result.answer))

    def cancel(self) -> None:
        self.orchestrator.cancel()

    def reset(self) -> None:
        """Clear conversation state (keeps the loaded model)."""
        self.history.clear()

    # ------------------------------------------------------------ watchdog
    def _assess_memory(self):
        try:
            import psutil

            available = psutil.virtual_memory().available
        except Exception:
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

    # ------------------------------------------------------------- status
    def status(self) -> dict:
        """Session Plan + Capability Class for display (§27 API contract)."""
        p, s = self.session_plan, self.session_plan.generation
        return {
            "capability_class": p.capability_class,
            "provisional_class": self.record.provisional_class_from_profile,
            "model": {
                "tier": s.tier, "name": self.metadata.name,
                "params_b": s.params_b, "quantized_gib": s.quantized_gib,
                "context_length": p.context.context_length,
                "context_ceiling": self.metadata.context_ceiling,
                "est_decode_tok_s": s.est_decode_tok_s,
            },
            "host": {
                "cpu": self.profile.cpu.model,
                "physical_cores": self.profile.cpu.physical_cores,
                "ram_total_gib": round(self.profile.memory.total_bytes / 2**30, 1),
                "threads": p.thread_count,
            },
            "budget_gib": {
                "assistant": round(p.budget.assistant_budget_bytes / 2**30, 2),
                "generation": round(p.budget.generation_bytes / 2**30, 2),
                "kv_cache": round(p.budget.kv_cache_bytes / 2**30, 2),
            },
            "features": {
                "reranking": p.features.reranking,
                "code_execution": p.features.code_execution,
                "speculative_decoding": p.features.speculative_decoding,
            },
            "degraded": p.degraded,
            "tools": [t.name for t in self.tools.specs()],
            "index": self.index_name if self.retriever else None,
            "sandbox": {"engine": "bubblewrap" if Sandbox.available() else "unavailable",
                        "network": self.config.sandbox_network,
                        "workspace": str(self.sandbox.workspace)},
            "provisioning_plan_version": self.provisioning_plan.plan_version,
            "history_turns": len(self.history),
            "last_watchdog": self.last_watchdog,
        }

    def reprovision(self) -> dict:
        """Request a re-provision (§27). Rebuilds the pinned plan; indices must be
        rebuilt separately by re-ingesting."""
        self.provisioning_plan = plan_provisioning(
            profile=self.profile, record=self.record, reprovision=True)
        return {"plan_version": self.provisioning_plan.plan_version,
                "note": "Provisioning plan re-pinned. Re-run `index` to rebuild indices."}

    # ------------------------------------------------------------ internals
    def _build_retriever(self, index_name: str):
        from retrieval import guard
        from retrieval.embedding import Embedder
        from retrieval.retriever import Retriever
        from retrieval.store import IndexStore

        store = IndexStore(index_name)
        if not store.exists():
            return None
        feats = self.session_plan.features
        try:
            return Retriever(
                store, self.provisioning_plan,
                embedder=Embedder(self.provisioning_plan.embedding_model_id),
                rerank_enabled=feats.reranking,
                candidates=self.config.retrieval_candidates,
                final_k=self.config.final_chunk_count, rrf_k=self.config.rrf_k,
                hyde_enabled=feats.hyde, multi_hop_enabled=feats.multi_hop,
                gateway=self.engine.gateway)
        except guard.IndexIncompatibleError:
            return None

    def close(self) -> None:
        self.engine.close()
