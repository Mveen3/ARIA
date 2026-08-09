"""Orchestration data model (Architecture §25–§26)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolSpec:
    """A tool's contract: name, argument schema, capability scope, side effects (§26)."""

    name: str
    description: str
    parameters: dict[str, str]          # arg name -> description
    side_effect: str                    # "none" | "filesystem" | "process"
    handler: Callable[..., ToolResult] = field(repr=False, default=None)

    def schema_line(self) -> str:
        args = ", ".join(f"{k}" for k in self.parameters)
        return f"- {self.name}({args}) — {self.description} [side effect: {self.side_effect}]"


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    content: str
    error: str = ""

    def observation(self, limit: int = 2000) -> str:
        body = self.content if self.ok else f"ERROR: {self.error}"
        if len(body) > limit:
            body = body[:limit] + f"\n… [truncated, {len(body)} chars]"
        return body


@dataclass(frozen=True)
class AgentStep:
    index: int
    kind: str                           # "tool_call" | "final" | "error" | "limit"
    thought: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""


@dataclass(frozen=True)
class AgentResult:
    query: str
    answer: str
    steps: tuple[AgentStep, ...]
    stopped_reason: str                 # "final" | "step_limit" | "error"
    task_profile: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "task_profile": self.task_profile,
            "stopped_reason": self.stopped_reason,
            "steps": [dataclasses.asdict(s) for s in self.steps],
        }
