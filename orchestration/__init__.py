"""Orchestration Layer (Architecture §25–§26, Build Order Phase 6).

Composes inference (Phase 4), retrieval (Phase 5), and a bounded tool set into
assistant behavior. A reason–act (ReAct) loop lets the model reason, call a tool,
observe the result, and repeat until it emits a final answer or hits the per-turn
step limit (§25). Every model-proposed side effect passes through an
OS-enforced Execution Sandbox (§26, §29) — the trust boundary between model output
and the host.

Public entry points:

    from orchestration import Orchestrator, Sandbox, ToolRegistry
"""

from .orchestrator import Orchestrator
from .sandbox import Sandbox
from .tools import ToolRegistry

__all__ = ["Orchestrator", "Sandbox", "ToolRegistry"]
