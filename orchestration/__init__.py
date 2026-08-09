"""Orchestration Layer — the reason-act loop, its tools, and the safety gate.

Composes inference and retrieval into assistant behaviour: the model reasons,
calls a tool, observes the result, and repeats until it answers or hits the
per-turn step limit.

The trust boundary is :mod:`orchestration.safety`. Every action the model
proposes is classified before it runs, and anything that would change the
machine is suspended until the user approves it.

Public entry points:

    from orchestration import Executor, Orchestrator, ToolRegistry, safety
"""

from . import safety
from .executor import Executor
from .orchestrator import Orchestrator
from .tools import ToolRegistry

__all__ = ["Executor", "Orchestrator", "ToolRegistry", "safety"]
