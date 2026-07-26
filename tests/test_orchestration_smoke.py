"""Phase 6 smoke tests — Orchestration Layer: sandbox, tools, ReAct loop.

Three groups:
  * **Sandbox isolation** (needs bwrap; skipped otherwise): the security boundary
    — network denied, writes confined to the workspace, the host untouched,
    runaway killed (§26, §29).
  * **Tools** (no model): read-scope confinement, side-effect gating, dispatch of
    unknown/bad calls.
  * **ReAct loop** (fake gateway, no model): tool-call parsing, a tool round-trip,
    and the per-turn step bound (§25).

Run:  python -m pytest tests/ -q
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from inference.models import BoundaryType, GenerationChunk, PrefixHandle
from orchestration import task_steering
from orchestration.orchestrator import Orchestrator, _parse_tool_call
from orchestration.sandbox import Sandbox, SandboxLimits
from orchestration.tools import ToolRegistry

_HAS_BWRAP = Sandbox.available()
skip_no_bwrap = pytest.mark.skipif(not _HAS_BWRAP, reason="bubblewrap not installed")


# ------------------------------------------------------------- sandbox (§26)
@skip_no_bwrap
def test_sandbox_runs_and_confines_writes(tmp_path):
    ws = tmp_path / "ws"
    sb = Sandbox(ws, read_roots=[tmp_path], limits=SandboxLimits(wall_seconds=8))
    assert sb.run_python("print(6*7)").stdout.strip() == "42"
    assert sb.write_file("ok.txt", "hi").ok
    assert (ws / "ok.txt").read_text() == "hi"
    # A write escaping the workspace is refused before it runs.
    esc = sb.write_file("../escape.txt", "x")
    assert not esc.ok and not (tmp_path / "escape.txt").exists()


@skip_no_bwrap
def test_sandbox_denies_network(tmp_path):
    sb = Sandbox(tmp_path / "ws", limits=SandboxLimits(wall_seconds=8))
    r = sb.run_python("import socket; socket.create_connection(('1.1.1.1',53),timeout=3)")
    assert not r.ok        # network namespace unshared → unreachable


@skip_no_bwrap
def test_sandbox_leaves_host_untouched(tmp_path):
    host = tmp_path / "host.txt"
    host.write_text("SECRET")
    sb = Sandbox(tmp_path / "ws", read_roots=[tmp_path], limits=SandboxLimits(wall_seconds=8))
    sb.run_python(f"open({str(host)!r}, 'w').write('HACKED')")   # ro-bind → discarded
    assert host.read_text() == "SECRET"


@skip_no_bwrap
def test_sandbox_timeout_kills_runaway(tmp_path):
    sb = Sandbox(tmp_path / "ws", limits=SandboxLimits(cpu_seconds=2, wall_seconds=4))
    r = sb.run_python("while True: pass")
    assert (not r.ok) or r.timed_out


# ---------------------------------------------------------------- tools (§26)
def _registry(tmp_path, **kw):
    read_root = tmp_path / "src"
    read_root.mkdir(exist_ok=True)
    (read_root / "hello.txt").write_text("HELLO WORLD")
    sb = Sandbox(tmp_path / "ws", read_roots=[read_root])
    return ToolRegistry(sandbox=sb, read_roots=[read_root], **kw), read_root


def test_read_file_is_confined_to_read_roots(tmp_path):
    reg, root = _registry(tmp_path)
    assert reg.dispatch("read_file", {"path": str(root / "hello.txt")}).ok
    # A path outside the read-roots is refused.
    out = reg.dispatch("read_file", {"path": "/etc/passwd"})
    assert not out.ok and "outside" in out.error


def test_side_effect_tools_are_gated(tmp_path):
    reg, _ = _registry(tmp_path, allow_exec=False, allow_write=False)
    names = {s.name for s in reg.specs()}
    assert "run_code" not in names and "write_file" not in names
    reg2, _ = _registry(tmp_path, allow_exec=True, allow_write=True)
    names2 = {s.name for s in reg2.specs()}
    assert {"run_code", "run_shell", "write_file"} <= names2


def test_dispatch_unknown_and_bad_args(tmp_path):
    reg, _ = _registry(tmp_path)
    assert not reg.dispatch("nope", {}).ok
    assert not reg.dispatch("read_file", {"wrong": "arg"}).ok   # missing 'path'


# --------------------------------------------------------------- parsing (§25)
def test_parse_tool_call_variants():
    a = _parse_tool_call('think<tool_call>{"name":"retrieve","arguments":{"query":"x"}}</tool_call>')
    assert a == ("retrieve", {"query": "x"}, "think")
    # Lenient: arguments at top level.
    b = _parse_tool_call('<tool_call>{"name":"run_code","code":"print(1)"}</tool_call>')
    assert b[0] == "run_code" and b[1] == {"code": "print(1)"}
    # No tool call → None (it's a final answer).
    assert _parse_tool_call("Here is the final answer.") is None
    # Malformed JSON → None.
    assert _parse_tool_call("<tool_call>{not json}</tool_call>") is None


# ------------------------------------------------------------ task steering (§25)
def test_task_steering_picks_profiles():
    assert task_steering.select_profile("fix this def foo() bug",
                                        has_retrieved_context=False).name == "grounded-coding"
    assert task_steering.select_profile("what's the capital of France",
                                        has_retrieved_context=False).name == "general"


# --------------------------------------------------------------- ReAct loop (§25)
class _FakeGateway:
    """Scripted gateway: emits the next canned response per generate call."""

    def __init__(self, responses):
        self._responses = list(responses)
        self._i = 0

    def configure_sampling(self, **kw):
        pass

    def prefill(self, prefix):
        return PrefixHandle(key="k", n_tokens=1, cache_hit=False)

    def generate_stream(self, handle, suffix, *, max_tokens=512, stop=()):
        text = self._responses[min(self._i, len(self._responses) - 1)]
        self._i += 1
        for ch in text:
            yield GenerationChunk(BoundaryType.TOKEN, text=ch)
        yield GenerationChunk(BoundaryType.FINAL_ANSWER, payload=text)


def test_react_loop_tool_then_final(tmp_path):
    reg, root = _registry(tmp_path)
    gw = _FakeGateway([
        f'<tool_call>{{"name":"read_file","arguments":{{"path":"{root / "hello.txt"}"}}}}</tool_call>',
        "The file says HELLO WORLD.",
    ])
    orch = Orchestrator(gw, reg, max_steps=4)
    result = orch.run("what does hello.txt say?")
    assert result.stopped_reason == "final"
    assert "HELLO WORLD" in result.answer
    assert any(s.kind == "tool_call" and s.tool_name == "read_file" for s in result.steps)


def test_react_loop_is_bounded(tmp_path):
    reg, _ = _registry(tmp_path)
    # Always emits a tool call → never finalizes → must stop at the step limit.
    gw = _FakeGateway(['<tool_call>{"name":"list_dir","arguments":{"path":"' + str(tmp_path) + '"}}</tool_call>'])
    orch = Orchestrator(gw, reg, max_steps=3)
    result = orch.run("loop forever")
    assert result.stopped_reason == "step_limit"
    assert len([s for s in result.steps if s.kind == "tool_call"]) == 3



def test_conversational_queries_skip_grounding():
    """A question about the chat itself must not be grounded on files —
    retrieval adds noise and can make the model deny what it was just told."""
    from orchestration.orchestrator import _CONVERSATIONAL, _SELF_CONTAINED

    for q in ["What number did I say?", "what did i just tell you",
              "repeat that please", "you said something earlier"]:
        assert _CONVERSATIONAL.search(q), q
    for q in ["compute the sum of squares", "run this python code"]:
        assert _SELF_CONTAINED.search(q), q
    # Genuine knowledge questions must STILL be grounded.
    for q in ["how does the memory watchdog work",
              "what does the Index Compatibility Guard prevent"]:
        assert not _CONVERSATIONAL.search(q) and not _SELF_CONTAINED.search(q), q

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
