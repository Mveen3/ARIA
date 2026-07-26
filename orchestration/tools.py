"""Tool Registry and tools (Architecture §26).

The bounded tool set, each with an explicit contract and capability scope:

    retrieve                query the local knowledge base        side effect: none
    read_file               read within an approved read-root     side effect: none
    list_dir / code_search  enumerate/search approved roots       side effect: none
    write_file              create/modify in the workspace        side effect: filesystem
    run_code / run_shell    execute code/command in the sandbox   side effect: process

Security model (§26, §29):
  * Read-only tools run in-process but are **path-confined** to the approved
    read-roots (realpath must stay inside a root; symlink escapes are rejected).
    They have no side effects, so no sandbox is required.
  * Every side-effecting tool (write_file, run_code, run_shell) executes **through
    the OS-enforced sandbox** — the workspace is the only writable path and there
    is no network. This upholds §33.6: every tool side effect is confined by the
    sandbox.
"""

from __future__ import annotations

from pathlib import Path

from .models import ToolResult, ToolSpec
from .sandbox import Sandbox, SandboxUnavailableError


class ToolRegistry:
    def __init__(
        self,
        *,
        sandbox: Sandbox,
        read_roots: list[str | Path],
        retriever=None,
        allow_exec: bool = False,
        allow_write: bool = True,
    ):
        self._sandbox = sandbox
        self._read_roots = [Path(r).resolve() for r in read_roots]
        self._retriever = retriever
        self._allow_exec = allow_exec
        self._allow_write = allow_write
        self._tools: dict[str, ToolSpec] = {}
        self._register_all()

    # ------------------------------------------------------------- registry
    def specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def dispatch(self, name: str, args: dict) -> ToolResult:
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(False, "", error=f"unknown tool '{name}'. "
                              f"Available: {', '.join(self._tools)}")
        try:
            return spec.handler(**args)
        except TypeError as exc:
            return ToolResult(False, "", error=f"bad arguments for {name}: {exc}")
        except SandboxUnavailableError as exc:
            return ToolResult(False, "", error=str(exc))
        except Exception as exc:  # tools must never crash the loop
            return ToolResult(False, "", error=f"{type(exc).__name__}: {exc}")

    def _register_all(self) -> None:
        add = self._tools.__setitem__
        if self._retriever is not None:
            add("retrieve", ToolSpec(
                "retrieve", "Search the local knowledge base for relevant, "
                "source-tagged chunks.", {"query": "what to search for"},
                "none", self._retrieve))
        add("read_file", ToolSpec(
            "read_file", "Read a text file within the approved read-roots.",
            {"path": "file path"}, "none", self._read_file))
        add("list_dir", ToolSpec(
            "list_dir", "List entries of a directory within the approved read-roots.",
            {"path": "directory path"}, "none", self._list_dir))
        add("code_search", ToolSpec(
            "code_search", "Grep for a string across the approved read-roots.",
            {"pattern": "text to find"}, "none", self._code_search))
        if self._allow_write:
            add("write_file", ToolSpec(
                "write_file", "Create/overwrite a file in the workspace (sandboxed).",
                {"path": "file path (in workspace)", "content": "file content"},
                "filesystem", self._write_file))
        if self._allow_exec:
            add("run_code", ToolSpec(
                "run_code", "Execute Python code in the sandbox (no network, "
                "workspace-only, resource-limited). Returns stdout/stderr.",
                {"code": "python source"}, "process", self._run_code))
            add("run_shell", ToolSpec(
                "run_shell", "Execute a shell command in the sandbox (no network, "
                "workspace-only, resource-limited).",
                {"command": "shell command"}, "process", self._run_shell))

    # ------------------------------------------------------- read-only tools
    def _confine_read(self, path: str) -> Path | None:
        try:
            rp = Path(path).expanduser().resolve()
        except OSError:
            return None
        for root in self._read_roots:
            if rp == root or root in rp.parents:
                return rp
        return None

    def _retrieve(self, query: str) -> ToolResult:
        if self._retriever is None:
            return ToolResult(False, "", error="retrieval is not configured")
        result = self._retriever.retrieve(query, k=5)
        if not result.chunks:
            return ToolResult(True, "(no relevant chunks found)")
        lines = []
        for i, sc in enumerate(result.chunks, 1):
            src = sc.chunk.source
            loc = f":{src.start_line}-{src.end_line}" if src.start_line else ""
            snippet = " ".join(sc.chunk.text.split())[:400]
            lines.append(f"[{i}] {src.path}{loc}\n{snippet}")
        return ToolResult(True, "\n\n".join(lines))

    def _read_file(self, path: str) -> ToolResult:
        rp = self._confine_read(path)
        if rp is None:
            return ToolResult(False, "", error=f"'{path}' is outside the approved read-roots.")
        if not rp.is_file():
            return ToolResult(False, "", error=f"not a file: {path}")
        try:
            text = rp.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return ToolResult(False, "", error=str(exc))
        return ToolResult(True, text)

    def _list_dir(self, path: str) -> ToolResult:
        rp = self._confine_read(path)
        if rp is None:
            return ToolResult(False, "", error=f"'{path}' is outside the approved read-roots.")
        if not rp.is_dir():
            return ToolResult(False, "", error=f"not a directory: {path}")
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in rp.iterdir())
        return ToolResult(True, "\n".join(entries) or "(empty)")

    def _code_search(self, pattern: str) -> ToolResult:
        hits = []
        for root in self._read_roots:
            for f in root.rglob("*"):
                if not f.is_file() or any(p in {".git", "data", "__pycache__"} for p in f.parts):
                    continue
                try:
                    for n, line in enumerate(f.read_text("utf-8", "replace").splitlines(), 1):
                        if pattern in line:
                            hits.append(f"{f}:{n}: {line.strip()[:160]}")
                            if len(hits) >= 40:
                                break
                except OSError:
                    continue
                if len(hits) >= 40:
                    break
        return ToolResult(True, "\n".join(hits) or f"(no matches for {pattern!r})")

    # -------------------------------------------------- side-effecting tools
    def _write_file(self, path: str, content: str) -> ToolResult:
        r = self._sandbox.write_file(path, content)
        return ToolResult(r.ok, r.stdout.strip() or "written", error=r.error or r.stderr)

    def _run_code(self, code: str) -> ToolResult:
        r = self._sandbox.run_python(code)
        return self._exec_result(r)

    def _run_shell(self, command: str) -> ToolResult:
        r = self._sandbox.run_shell(command)
        return self._exec_result(r)

    @staticmethod
    def _exec_result(r) -> ToolResult:
        if r.timed_out:
            return ToolResult(False, r.stdout, error=r.error)
        body = r.stdout
        if r.stderr.strip():
            body += ("\n[stderr]\n" + r.stderr)
        body = body.strip()
        if r.ok and not body:
            body = "(ran successfully, but produced no output — use print() to see values)"
        elif not r.ok and not body:
            body = r.error or f"exit code {r.exit_code}"
        return ToolResult(r.ok, body, error="" if r.ok else f"exit {r.exit_code}")
