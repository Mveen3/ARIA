"""Execution Sandbox — the security boundary (Architecture §26, §29).

"All code and shell execution and all file-writing side effects pass through
operating-system-enforced isolation, not a convention or a working-directory
constraint." On Linux this is realized with **bubblewrap** (user namespaces),
which gives, without root:

  * filesystem confinement — only the approved workspace is writable; approved
    read-roots are read-only; everything else is absent (a fresh tmpfs root);
  * a **default-deny network** — the sandbox unshares the network namespace, so
    there is simply no route out (verified: connections raise "Network is
    unreachable");
  * PID/IPC/UTS isolation — the child cannot see or signal host processes;
  * resource limits — CPU seconds, address space, process count, and file size
    via POSIX rlimits, plus a wall-clock timeout;
  * captured stdout/stderr.

Invariant (§26): no side effect can escape this policy. If bubblewrap is not
available, side-effecting tools are refused rather than run unsandboxed — the
security boundary is never silently dropped.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SandboxLimits:
    cpu_seconds: int = 10          # RLIMIT_CPU — hard CPU-time cap
    memory_mb: int = 2048          # RLIMIT_AS — address-space cap
    max_processes: int = 128       # RLIMIT_NPROC — fork-bomb protection
    max_file_mb: int = 64          # RLIMIT_FSIZE — output file-size cap
    wall_seconds: int = 15         # wall-clock timeout (runaway protection)


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    error: str = ""


class SandboxUnavailableError(RuntimeError):
    """Raised when no OS-enforced sandbox is available (§26: never run unsandboxed)."""


class Sandbox:
    def __init__(
        self,
        workspace: str | Path,
        read_roots: list[str | Path] | None = None,
        *,
        limits: SandboxLimits | None = None,
        network: str = "deny",
    ):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.read_roots = [Path(r).resolve() for r in (read_roots or [])]
        self.limits = limits or SandboxLimits()
        self.network = network

    @staticmethod
    def available() -> bool:
        return shutil.which("bwrap") is not None

    # ------------------------------------------------------------- public ops
    def run_python(self, code: str) -> SandboxResult:
        """Execute Python source inside the sandbox (fed via stdin)."""
        return self._exec(["/usr/bin/python3", "-I", "-"], stdin=code)

    def run_shell(self, command: str) -> SandboxResult:
        """Execute a shell command inside the sandbox."""
        return self._exec(["/bin/sh", "-c", command])

    def write_file(self, path: str | Path, content: str) -> SandboxResult:
        """Write a file THROUGH the sandbox, so a path escaping the workspace is
        physically blocked by the read-only mount (not just a Python check)."""
        target = self._resolve_in_workspace(path)
        if target is None:
            return SandboxResult(False, None, "", "", error=(
                f"Refused: {path} is outside the approved workspace {self.workspace}."))
        # The sandboxed writer only has the workspace writable, so even if the
        # path were malicious the OS blocks an out-of-workspace write.
        code = (
            "import sys, pathlib\n"
            f"p = pathlib.Path({str(target)!r})\n"
            "p.parent.mkdir(parents=True, exist_ok=True)\n"
            "p.write_text(sys.stdin.read())\n"
            "print('wrote', p)\n"
        )
        return self._exec(["/usr/bin/python3", "-I", "-c", code], stdin=content)

    # --------------------------------------------------------------- internals
    def _resolve_in_workspace(self, path: str | Path) -> Path | None:
        p = Path(path)
        if not p.is_absolute():
            p = self.workspace / p
        try:
            rp = p.resolve()
        except OSError:
            return None
        if rp == self.workspace or self.workspace in rp.parents:
            return rp
        return None

    def _ulimit_script(self) -> str:
        """POSIX ulimits applied INSIDE the sandbox (the namespaced UID starts
        clean, so a process cap here is safe — setting RLIMIT_NPROC on the bwrap
        parent instead breaks namespace creation). Then exec the real command."""
        lim = self.limits
        return (
            f"ulimit -t {lim.cpu_seconds} 2>/dev/null; "
            f"ulimit -v {lim.memory_mb * 1024} 2>/dev/null; "
            f"ulimit -f {lim.max_file_mb * 2048} 2>/dev/null; "
            f"ulimit -u {lim.max_processes} 2>/dev/null; "
            'exec "$@"'
        )

    def _bwrap_argv(self, argv: list[str]) -> list[str]:
        cmd = [
            "bwrap",
            "--unshare-all",            # includes --unshare-net → default-deny network
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "HOME", str(self.workspace),
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
        ]
        # System dirs the interpreter/shell need, read-only.
        for d in ("/usr", "/bin", "/lib", "/lib64", "/sbin"):
            if Path(d).exists():
                cmd += ["--ro-bind", d, d]
        # Approved read-roots (read-only), then the workspace (read-write) LAST so
        # it overrides any overlapping read-only bind.
        for root in self.read_roots:
            if root.exists():
                cmd += ["--ro-bind", str(root), str(root)]
        cmd += ["--bind", str(self.workspace), str(self.workspace)]
        cmd += ["--chdir", str(self.workspace), "--"]
        # Resource limits are applied inside via a tiny sh wrapper, then exec.
        cmd += ["/bin/sh", "-c", self._ulimit_script(), "aria-sandbox"]
        cmd += argv
        return cmd

    def _exec(self, argv: list[str], *, stdin: str | None = None) -> SandboxResult:
        if not self.available():
            raise SandboxUnavailableError(
                "bubblewrap (bwrap) is not installed; refusing to run a side-effecting "
                "tool without OS-enforced isolation (§26). Install it: "
                "conda install -c conda-forge bubblewrap.")
        try:
            proc = subprocess.run(
                self._bwrap_argv(argv),
                input=stdin,
                capture_output=True,
                text=True,
                timeout=self.limits.wall_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return SandboxResult(
                False, None, _dec(exc.stdout), _dec(exc.stderr),
                timed_out=True,
                error=f"Timed out after {self.limits.wall_seconds}s wall clock.")
        except OSError as exc:
            return SandboxResult(False, None, "", "", error=f"Sandbox exec failed: {exc}")
        return SandboxResult(
            ok=(proc.returncode == 0),
            exit_code=proc.returncode,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
        )


def _dec(b) -> str:
    if b is None:
        return ""
    return b if isinstance(b, str) else b.decode("utf-8", "replace")
