"""Console output policy — one place that decides what the user sees.

The old CLI printed a running commentary from every layer: `[registry] …`,
`[agent] …`, `[calibrate] …`, plus llama.cpp's own C-level chatter. That made an
ordinary run look like a debug session. The rule now is:

  * **Progress is a line, not a log.** A stage prints one line that updates in
    place and ends with a one-line result. Nested work updates the same line.
  * **Detail is opt-in.** Anything a user would not act on is a ``detail`` and is
    printed only when ``ARIA_VERBOSE=1``.
  * **Errors are always shown**, in full, with the next action to take.

``quiet_native_stderr`` handles the part Python's logging cannot: llama.cpp
writes its backend banner straight to file descriptor 2 as the shared library
loads, so the only way to silence it is to redirect the descriptor itself.
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from typing import TextIO

_ANSI = {
    "dim": "\033[90m",
    "bold": "\033[1m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "red": "\033[31m",
    "cyan": "\033[36m",
    "reset": "\033[0m",
}


def _verbose_default() -> bool:
    return os.environ.get("ARIA_VERBOSE", "").strip().lower() in ("1", "true", "yes")


class Console:
    """Writes to stderr so stdout stays clean for real output."""

    def __init__(self, stream: TextIO | None = None, *, verbose: bool | None = None):
        self._out = stream or sys.stderr
        self.verbose = _verbose_default() if verbose is None else verbose
        self._color = self._out.isatty()
        self._live = False           # a step line is open and awaiting its result

    # ------------------------------------------------------------- formatting
    def _c(self, text: str, style: str) -> str:
        if not self._color:
            return text
        return f"{_ANSI[style]}{text}{_ANSI['reset']}"

    def _write(self, text: str) -> None:
        self._out.write(text)
        self._out.flush()

    def _clear_line(self) -> None:
        if self._color:
            self._write("\r\033[2K")
        else:
            self._write("\n")

    # ----------------------------------------------------------------- output
    def say(self, text: str = "") -> None:
        """A plain line the user is meant to read."""
        self._end_live()
        self._write(text + "\n")

    def detail(self, text: str) -> None:
        """Diagnostic noise — shown only under ARIA_VERBOSE=1."""
        if not self.verbose:
            return
        self._end_live()
        self._write(self._c("  · " + text, "dim") + "\n")

    def warn(self, text: str) -> None:
        self._end_live()
        self._write(self._c("  ! ", "yellow") + text + "\n")

    def error(self, text: str) -> None:
        self._end_live()
        self._write(self._c("  ✗ ", "red") + text + "\n")

    def ok(self, text: str) -> None:
        self._end_live()
        self._write(self._c("  ✓ ", "green") + text + "\n")

    # ------------------------------------------------------------------ steps
    def step(self, label: str, *, index: int | None = None, total: int | None = None):
        """Context manager for one stage of a longer run.

        Prints ``  2/6  Calibration …`` immediately, lets the body replace the
        trailing text with live progress, and rewrites the whole line with the
        outcome on exit. On a non-tty (a log file, a pipe) the same information
        is emitted as ordinary sequential lines.
        """
        return _Step(self, label, index, total)

    # ------------------------------------------------------------------ live
    def _begin_live(self, text: str) -> None:
        self._end_live()
        self._write(text)
        self._live = True

    def _update_live(self, text: str) -> None:
        if not self._live:
            return self._begin_live(text)
        if self._color:
            self._write("\r\033[2K" + text)
        # On a non-tty we simply drop intermediate frames: rewriting is
        # impossible, and echoing every frame is exactly the noise this avoids.

    def _end_live(self, final: str | None = None) -> None:
        if not self._live:
            if final:
                self._write(final + "\n")
            return
        if final is not None:
            if self._color:
                self._write("\r\033[2K" + final + "\n")
            else:
                self._write(final + "\n")
        else:
            self._write("\n")
        self._live = False


class _Step:
    def __init__(self, console: Console, label: str, index: int | None, total: int | None):
        self._console = console
        self._label = label
        self._prefix = (f"  {index}/{total}  " if index and total else "  ")
        self._t0 = 0.0
        self._result: str | None = None
        self._failed = False

    # ---------------------------------------------------------- body helpers
    def progress(self, text: str) -> None:
        """Replace the live tail of this step's line."""
        head = self._prefix + f"{self._label:<22}"
        self._console._update_live(head + self._console._c(text, "dim"))

    def result(self, text: str) -> None:
        """Set the summary shown once the step finishes."""
        self._result = text

    def fail(self, text: str) -> None:
        self._result = text
        self._failed = True

    # ------------------------------------------------------------- protocol
    def __enter__(self) -> _Step:
        self._t0 = time.perf_counter()
        head = self._prefix + f"{self._label:<22}"
        self._console._begin_live(head + self._console._c("…", "dim"))
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        elapsed = time.perf_counter() - self._t0
        mark = self._console._c("✓", "green")
        if exc_type is not None or self._failed:
            mark = self._console._c("✗", "red")
        body = self._result or ("failed" if exc_type else "done")
        took = self._console._c(f"({_fmt_secs(elapsed)})", "dim")
        head = self._prefix + f"{self._label:<22}"
        self._console._end_live(f"{head}{mark} {body} {took}")
        return False


def _fmt_secs(s: float) -> str:
    if s < 60:
        return f"{s:.1f}s"
    m, sec = divmod(int(s), 60)
    return f"{m}m{sec:02d}s"


@contextlib.contextmanager
def quiet_native_stderr(enabled: bool = True):
    """Silence writes to file descriptor 2 from native code inside the block.

    llama.cpp announces its Vulkan/CPU backends the moment the shared object is
    loaded — before any Python logging callback can exist — so a plain
    ``logging`` level cannot suppress it. Redirecting the descriptor can, and it
    is scoped tightly around library import and model load so a genuine crash
    message on the way out is still visible.
    """
    if not enabled or _verbose_default():
        yield
        return
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


console = Console()
