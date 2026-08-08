"""Small, dependency-free helpers shared by the detection modules.

Detection touches files, sysfs and external tools that may be missing or
permission-guarded. The Profiler must *never guess* and must *never crash*
(Architecture §4, §10). These helpers make "try, and degrade to a clear
unknown" the default rather than the exception.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2


def read_text(path: str | Path) -> str | None:
    """Read a text file, returning None on any error (missing, no perms)."""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def read_first_line(path: str | Path) -> str | None:
    text = read_text(path)
    if text is None:
        return None
    return text.splitlines()[0].strip() if text else None


def read_int(path: str | Path) -> int | None:
    line = read_first_line(path)
    if line is None:
        return None
    try:
        return int(line)
    except ValueError:
        return None


def have_command(name: str) -> bool:
    """True if an executable is on PATH (used only for detection, never at request time)."""
    return shutil.which(name) is not None


def run_command(args: list[str], timeout: float = 4.0) -> str | None:
    """Run a short, read-only detection command. Returns stdout or None.

    Kept strictly local and best-effort: any failure yields None so the caller
    can fall back to another detection path.
    """
    if not args or shutil.which(args[0]) is None:
        return None
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 and not result.stdout:
        return None
    return result.stdout


def module_installed(module: str) -> tuple[bool, str]:
    """Return (installed, version) for an importable module without importing heavy state.

    Uses importlib.metadata so we do not actually import the (possibly heavy)
    backend module during profiling.
    """
    import importlib.metadata as md
    import importlib.util as iu

    try:
        spec = iu.find_spec(module)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return False, ""
    # Ask the installed metadata which distribution actually ships this module.
    # Guessing from the module name alone misses the common case where the two
    # differ (llama_cpp ships in llama-cpp-python), which silently reported a
    # correctly-detected backend as version "unknown".
    try:
        for dist in md.packages_distributions().get(module, ()):
            try:
                return True, md.version(dist)
            except md.PackageNotFoundError:
                continue
    except Exception:       # pragma: no cover - metadata can be malformed
        pass
    # Fall back to the name-based guesses, then the module's own attribute.
    for dist in (module, module.replace("_", "-")):
        try:
            return True, md.version(dist)
        except md.PackageNotFoundError:
            continue
    return True, "unknown"
