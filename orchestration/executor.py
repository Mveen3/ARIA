"""Execution — running approved actions on the real machine.

Execution is direct: an assistant that cannot see ``/etc``, read ``journalctl``
or install a missing package is not a machine assistant. The guarantees therefore
sit around the execution rather than under it:

    what may run      → :mod:`orchestration.safety` classifies every action, and
                        anything that changes the machine needs the user's
                        explicit approval first
    what it costs     → wall-clock timeout, output caps, and process-group kill,
                        so a runaway command cannot hang the assistant
    what it destroys  → every overwrite and delete is copied into a timestamped
                        backup first, so "yes" is a decision the user can walk
                        back from

The last one is the important one. Confirmation prompts train people to click
through; a backup is what makes the click survivable.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from runtime import paths

# Output beyond this is truncated: the model cannot use a megabyte of log, and
# the context window certainly cannot.
MAX_OUTPUT_CHARS = 20_000
DEFAULT_TIMEOUT_S = 60


@dataclass(frozen=True)
class ExecResult:
    ok: bool
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    error: str = ""
    duration_s: float = 0.0
    backup: str = ""

    def combined(self) -> str:
        body = self.stdout
        if self.stderr.strip():
            body += ("\n[stderr]\n" if body else "") + self.stderr
        return body.strip()


class Executor:
    """Runs commands, writes files, and keeps the receipts."""

    def __init__(self, workspace: str | Path = "workspace", *,
                 timeout_s: int = DEFAULT_TIMEOUT_S,
                 backups: bool = True):
        self.workspace = Path(workspace).expanduser().resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s
        self.backups = backups
        self._backup_root = paths.sub("backups")

    # ------------------------------------------------------------- processes
    def run_shell(self, command: str, *, cwd: str | Path | None = None,
                  timeout_s: int | None = None) -> ExecResult:
        """Run a shell command with the user's own environment and permissions."""
        shell = "/bin/bash" if os.name == "posix" else shutil.which("bash")
        if not shell:
            return ExecResult(False, None, "", "", error="Shell commands require Bash. Python and native reports are available.")
        return self._spawn([shell, "-lc", command], cwd=cwd, timeout_s=timeout_s)

    def run_report(self, argv: list[str], *, timeout_s: int) -> ExecResult:
        """Run a fixed local diagnostic without starting a login shell."""
        return self._spawn(argv, timeout_s=timeout_s)

    def run_python(self, code: str, *, timeout_s: int | None = None) -> ExecResult:
        """Run Python in a child interpreter (never in ARIA's own process)."""
        return self._spawn([sys.executable, "-I", "-"], stdin=code, timeout_s=timeout_s)

    def _spawn(self, argv: list[str], *, stdin: str | None = None,
               cwd: str | Path | None = None,
               timeout_s: int | None = None) -> ExecResult:
        timeout = timeout_s or self.timeout_s
        started = time.perf_counter()
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(cwd) if cwd else str(self.workspace),
                # Its own process group, so a timeout kills the children too —
                # a shell pipeline that outlives its parent is exactly the kind
                # of runaway this has to be able to stop.
                start_new_session=(os.name == "posix"),
                errors="replace",
            )
        except OSError as exc:
            return ExecResult(False, None, "", "", error=f"could not start: {exc}")

        try:
            out, err = proc.communicate(input=stdin, timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            self._kill_group(proc)
            out, err = proc.communicate()
            timed_out = True
        duration = time.perf_counter() - started

        return ExecResult(
            ok=(proc.returncode == 0 and not timed_out),
            exit_code=proc.returncode,
            stdout=_truncate(out or ""),
            stderr=_truncate(err or ""),
            timed_out=timed_out,
            error=f"timed out after {timeout}s" if timed_out else "",
            duration_s=round(duration, 2),
        )

    @staticmethod
    def _kill_group(proc: subprocess.Popen) -> None:
        if os.name == "nt":
            import psutil

            try:
                parent = psutil.Process(proc.pid)
                children = parent.children(recursive=True)
                parent.kill()
                for child in children:
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
            except psutil.NoSuchProcess:
                pass
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            time.sleep(0.5)
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    # ------------------------------------------------------------ filesystem
    def write_file(self, path: str | Path, content: str) -> ExecResult:
        """Write a file, backing up whatever was there before."""
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = self.workspace / target
        backup = ""
        try:
            if target.exists():
                backup = self.backup(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            return ExecResult(False, None, "", "", error=str(exc))
        note = f"wrote {target} ({len(content)} bytes)"
        if backup:
            note += f"; previous version saved to {backup}"
        return ExecResult(True, 0, note, "", backup=backup)

    def delete_file(self, path: str | Path) -> ExecResult:
        """Delete a file or directory, keeping a copy first."""
        target = Path(path).expanduser()
        if not target.exists():
            return ExecResult(False, None, "", "", error=f"{target} does not exist")
        try:
            backup = self.backup(target)
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        except OSError as exc:
            return ExecResult(False, None, "", "", error=str(exc))
        note = f"deleted {target}"
        if backup:
            note += f"; a copy is in {backup}"
        return ExecResult(True, 0, note, "", backup=backup)

    def backup(self, path: str | Path) -> str:
        """Copy ``path`` into a timestamped backup directory. Returns its path."""
        if not self.backups:
            return ""
        source = Path(path).expanduser()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        destination = self._backup_root / stamp / source.name
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination, symlinks=True,
                                dirs_exist_ok=True)
            else:
                shutil.copy2(source, destination)
        except OSError:
            # A backup that cannot be taken must not silently block the action
            # the user approved; the caller reports the empty path.
            return ""
        return str(destination)


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    dropped = len(text) - limit
    return text[:limit] + f"\n… [{dropped} more characters truncated]"
