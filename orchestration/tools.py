"""Tool Registry — what the assistant can do, and what it must ask about first.

Reads cover the whole filesystem rather than one approved root, because "why is
my laptop doing X" is usually answered by a file the user never thought to point
at. Execution runs against the real system. The web is reachable.

The compensating control is that **every action is reviewed before it runs**
(:mod:`orchestration.safety`) and anything that changes the machine stops for the
user's approval:

    reviewed SAFE     runs immediately (reads, listings, read-only commands,
                      pure computation)
    reviewed CONFIRM  suspended; the user sees the exact command and decides
    reviewed BLOCK    refused, with the command shown so the user can run it
                      themselves

``approve`` is injected by the front-end — the web UI shows a card with the
command, the terminal asks on stdin. When no approver is wired up, CONFIRM
actions are refused rather than run, so a headless caller can never bypass the
gate by omitting it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from itertools import chain, islice
from collections.abc import Callable
from pathlib import Path
from fnmatch import fnmatch

from retrieval import freshness

from . import safety, system_tools, web_tools
from .executor import Executor
from .models import ToolResult, ToolSpec
from .safety import Action, Risk

ApprovalFn = Callable[[Action, safety.Verdict], bool]

_MAX_LISTING = 400
_MAX_MATCHES = 60
_MAX_FILE_CHARS = 60_000


class ToolRegistry:
    def __init__(
        self,
        *,
        executor: Executor,
        retriever=None,
        approve: ApprovalFn | None = None,
        allow_exec: bool = True,
        allow_write: bool = True,
        allow_web: bool = True,
        search_roots: list[str | Path] | None = None,
    ):
        self._executor = executor
        self._retriever = retriever
        self._approve = approve
        self._allow_exec = allow_exec
        self._allow_write = allow_write
        self._allow_web = allow_web
        self._search_roots = [Path(r).expanduser() for r in (search_roots or [Path.home()])]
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
            # Tell the model the parameter names rather than echoing a Python
            # signature error at it; a small model can act on the former.
            expected = ", ".join(f"{k} ({v})" for k, v in spec.parameters.items())
            return ToolResult(False, "", error=(
                f"{name} was called with {list(args)}. It takes: {expected}. "
                f"Call it again with exactly those argument names. ({exc})"))
        except Exception as exc:  # tools must never crash the loop
            return ToolResult(False, "", error=f"{type(exc).__name__}: {exc}")

    def _register_all(self) -> None:
        add = self._tools.__setitem__
        if self._retriever is not None:
            add("retrieve", ToolSpec(
                "retrieve", "Search the user's indexed files by MEANING. Use this "
                "for questions about their documents, code or notes — it "
                "understands paraphrases. Returns source-tagged excerpts.",
                {"query": "the question, in natural language"}, "none", self._retrieve))
        add("read_file", ToolSpec(
            "read_file", "Read any text file on this machine.",
            {"path": "absolute or ~ path"}, "none", self._read_file))
        add("list_dir", ToolSpec(
            "list_dir", "List the contents of a directory.",
            {"path": "directory path"}, "none", self._list_dir))
        add("find_files", ToolSpec(
            "find_files", "Find files by name pattern (glob), e.g. '*.service'.",
            {"pattern": "glob pattern", "path": "directory to search (optional)"},
            "none", self._find_files))
        add("search_text", ToolSpec(
            "search_text", "Find an EXACT string in files, like grep. Use short "
            "literal text (a function name, an error message), never a whole "
            "question — for questions use retrieve instead.",
            {"pattern": "exact text to find", "path": "directory to search (optional)"},
            "none", self._search_text))
        add("system_report", ToolSpec(
            "system_report",
            "Live machine state. Topics: " + system_tools.available_topics() + ".",
            {"topic": "one of the topic names"}, "none", self._system_report))
        if self._allow_exec:
            add("run_shell", ToolSpec(
                "run_shell", "Run a shell command on this machine. Read-only "
                "commands run immediately; anything that changes the system is "
                "shown to the user for approval first.",
                {"command": "the shell command"}, "system", self._run_shell))
            add("run_code", ToolSpec(
                "run_code", "Run Python. Pure computation runs immediately; code "
                "that touches the system needs the user's approval.",
                {"code": "python source"}, "system", self._run_code))
        if self._allow_write:
            add("write_file", ToolSpec(
                "write_file", "Create or overwrite a file. Outside ARIA's own "
                "workspace this needs the user's approval, and the previous "
                "version is backed up.",
                {"path": "file path", "content": "new file content"},
                "filesystem", self._write_file))
            add("delete_file", ToolSpec(
                "delete_file", "Delete a file or directory. Always asks the user "
                "first, and keeps a backup copy.",
                {"path": "path to delete"}, "filesystem", self._delete_file))
        if self._allow_web:
            add("web_search", ToolSpec(
                "web_search", "Search the PUBLIC internet — error messages, "
                "package documentation, upstream bug reports. Never use this to "
                "find the user's own files or folders; that is what retrieve, "
                "find_files and list_dir are for.",
                {"query": "search terms"}, "network", self._web_search))
            add("web_fetch", ToolSpec(
                "web_fetch", "Fetch a web page and return its readable text.",
                {"url": "http(s) URL"}, "network", self._web_fetch))

    # ---------------------------------------------------------- the gate
    def _gate(self, action: Action) -> ToolResult | None:
        """Review an action. Returns None to proceed, or the refusal to return."""
        verdict = safety.review(action, workspace=self._executor.workspace)
        if verdict.risk is Risk.SAFE:
            return None
        if verdict.risk is Risk.BLOCK:
            return ToolResult(False, "", error=f"REFUSED — {verdict.reason}", refused=True)
        if self._approve is None:
            return ToolResult(False, "", error=f"NEEDS APPROVAL — {verdict.reason} No approval channel is connected.",
                              refused=True)
        if not self._approve(action, verdict):
            return ToolResult(False, "", error="The user declined this action. It was not run.", refused=True)
        return None

    # ------------------------------------------------------- read-only tools
    def _retrieve(self, query: str) -> ToolResult:
        if self._retriever is None:
            return ToolResult(False, "", error="no index is available")
        result = self._retriever.retrieve(query, k=5)
        if not result.chunks:
            return ToolResult(True, "(nothing relevant in the index)")
        lines = []
        for index, scored in enumerate(result.chunks, 1):
            source = scored.chunk.source
            location = f":{source.start_line}-{source.end_line}" if source.start_line else ""
            if scored.stale:
                # Same rule as the Orchestrator's auto-grounding: the path is
                # still worth returning, the snapshot text is not — so refresh
                # it from disk rather than hand back text known to be wrong.
                current = freshness.current_excerpt(source.path, limit=500)
                if current:
                    lines.append(f"[{index}] {source.path} (changed since it was "
                                 f"indexed; re-read from disk just now)\n{current}")
                else:
                    lines.append(f"[{index}] {source.path}\n"
                                 f"[STALE] {freshness.describe(scored.stale)}")
                continue
            snippet = " ".join(scored.chunk.text.split())[:500]
            lines.append(f"[{index}] {source.path}{location}\n{snippet}")
        return ToolResult(True, "\n\n".join(lines))

    def _read_file(self, path: str) -> ToolResult:
        target = Path(path).expanduser()
        refusal = self._gate(Action("read_file", path=str(target)))
        if refusal is not None:
            return refusal
        if not target.exists():
            return ToolResult(False, "", error=f"no such file: {target}")
        if target.is_dir():
            return ToolResult(False, "", error=f"{target} is a directory; use list_dir")
        try:
            if not target.is_file():
                return ToolResult(False, "", error="expected a regular file")
            with target.open(encoding="utf-8", errors="replace") as stream:
                text = stream.read(_MAX_FILE_CHARS + 1)
        except OSError as exc:
            return ToolResult(False, "", error=f"cannot read {target}: {exc}")
        if len(text) > _MAX_FILE_CHARS:
            text = text[:_MAX_FILE_CHARS] + "\n… [file truncated]"
        return ToolResult(True, text)

    def _list_dir(self, path: str = ".") -> ToolResult:
        target = Path(path).expanduser()
        if safety.is_secret_path(target) or not target.is_dir():
            return ToolResult(False, "", error="directory unavailable")
        try:
            entries = sorted((p for p in target.iterdir() if not safety.is_secret_path(p)), key=lambda p: (not p.is_dir(), p.name))
        except OSError as exc:
            return ToolResult(False, "", error=f"cannot list {target}: {exc}")
        lines = []
        for entry in entries[:_MAX_LISTING]:
            try:
                size = "" if entry.is_dir() else f"  {entry.stat().st_size:>10,d} B"
            except OSError:
                size = ""
            lines.append(f"{entry.name}{'/' if entry.is_dir() else ''}{size}")
        if len(entries) > _MAX_LISTING:
            lines.append(f"… ({len(entries) - _MAX_LISTING} more entries)")
        return ToolResult(True, "\n".join(lines) or "(empty)")

    def _find_files(self, pattern: str, path: str = "") -> ToolResult:
        roots = [Path(path).expanduser()] if path else self._search_roots
        hits: list[str] = []
        for root in roots:
            if safety.is_secret_path(root) or not root.is_dir():
                continue
            for folder, dirs, files in os.walk(root, followlinks=False):
                dirs[:] = [d for d in dirs if not safety.is_secret_path(Path(folder) / d)]
                for name in dirs + files:
                    found = Path(folder) / name
                    if fnmatch(name, pattern) or found.relative_to(root).match(pattern):
                        if not safety.is_secret_path(found):
                            hits.append(str(found))
                            if len(hits) >= _MAX_MATCHES:
                                return ToolResult(True, "\n".join(hits))
        return ToolResult(True, "\n".join(hits) or f"(no files matching {pattern!r})")

    def _search_text(self, pattern: str, path: str = "") -> ToolResult:
        """Grep with ripgrep when it is installed, and a Python walk when it is not."""
        roots = [Path(path).expanduser()] if path else self._search_roots
        from retrieval.extractors import iter_source_files

        if not pattern:
            return ToolResult(False, "", error="provide a non-empty literal search string")
        files = chain.from_iterable(iter_source_files(root, all_formats=True) for root in roots)
        hits = []
        rg = shutil.which("rg")
        if rg:
            # Give rg only pre-screened files. Filtering its output afterwards
            # can expose protected contents when rg suppresses a lone filename.
            while batch := list(islice(files, 128)):
                proc = subprocess.run(
                    [rg, "--no-heading", "--with-filename", "--line-number", "--color=never",
                     "--max-count=3", "--max-columns=200", "--max-columns-preview",
                     "-F", "--", pattern, *batch], capture_output=True, text=True,
                    errors="replace", timeout=15, check=False)
                hits.extend(proc.stdout.splitlines())
                if len(hits) >= _MAX_MATCHES:
                    break
        else:
            for path in files:
                try:
                    with path.open("rb") as stream:
                        if b"\0" in stream.peek(4096)[:4096]:
                            continue
                        for number, line in enumerate(stream, 1):
                            decoded = line.decode("utf-8", errors="replace")
                            if pattern in decoded:
                                hits.append(f"{path}:{number}: {decoded.strip()[:180]}")
                            if len(hits) >= _MAX_MATCHES:
                                break
                except OSError:
                    continue
                if len(hits) >= _MAX_MATCHES:
                    break
        return ToolResult(True, "\n".join(hits[:_MAX_MATCHES]) or f"(no matches for {pattern!r})")

    def _system_report(self, topic: str = "overview") -> ToolResult:
        return ToolResult(True, system_tools.collect(topic.strip().lower(), self._executor))

    # -------------------------------------------------- side-effecting tools
    def _run_shell(self, command: str) -> ToolResult:
        refusal = self._gate(Action("run_shell", command=command))
        if refusal is not None:
            return refusal
        return self._exec_result(self._executor.run_shell(command))

    def _run_code(self, code: str) -> ToolResult:
        refusal = self._gate(Action("run_code", command=code))
        if refusal is not None:
            return refusal
        return self._exec_result(self._executor.run_python(code))

    def _write_file(self, path: str, content: str) -> ToolResult:
        path = str(self._executor.workspace / Path(path).expanduser())
        refusal = self._gate(Action("write_file", path=path, content=content))
        if refusal is not None:
            return refusal
        result = self._executor.write_file(path, content)
        return ToolResult(result.ok, result.stdout, error=result.error)

    def _delete_file(self, path: str) -> ToolResult:
        path = str(self._executor.workspace / Path(path).expanduser())
        refusal = self._gate(Action("delete_file", path=path))
        if refusal is not None:
            return refusal
        result = self._executor.delete_file(path)
        return ToolResult(result.ok, result.stdout, error=result.error)

    # ------------------------------------------------------------ web tools
    def approve_search(self, query: str) -> bool:
        return self._allow_web and self._gate(Action("web_search", command=query)) is None

    def _web_search(self, query: str) -> ToolResult:
        refusal = self._gate(Action("web_search", command=query))
        if refusal is not None:
            return refusal
        try:
            return ToolResult(True, web_tools.research(query))
        except web_tools.WebError as exc:
            return ToolResult(False, "", error=f"web search unavailable: {exc}")

    def _web_fetch(self, url: str) -> ToolResult:
        refusal = self._gate(Action("web_fetch", command=url))
        if refusal is not None:
            return refusal
        try:
            return ToolResult(True, web_tools.fetch(url))
        except web_tools.WebError as exc:
            return ToolResult(False, "", error=f"could not fetch {url}: {exc}")

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _exec_result(result) -> ToolResult:
        if result.timed_out:
            return ToolResult(False, result.stdout, error=result.error)
        body = result.combined()
        if result.ok and not body:
            body = "(ran successfully with no output — use print/echo to see values)"
        elif not result.ok and not body:
            body = result.error or f"exit code {result.exit_code}"
        return ToolResult(result.ok, body,
                          error="" if result.ok else f"exit {result.exit_code}")


def approval_summary(action: Action, verdict: safety.Verdict) -> dict:
    """The payload a front-end shows the user when asking to approve an action."""
    body = action.command or action.path
    return {
        "tool": action.tool,
        "risk": verdict.risk.value,
        "reason": verdict.reason,
        "summary": verdict.summary,
        "command": body,
        "preview": _preview(action),
    }


def _preview(action: Action) -> str:
    if action.tool == "write_file":
        return action.content
    return action.command


def normalize_path(path: str) -> str:
    """Expand ~ and environment variables the way a shell would."""
    return str(Path(os.path.expandvars(path)).expanduser())


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)
