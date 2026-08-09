"""Cross-cutting runtime services: console output and persistent setup state.

Everything here is deliberately dependency-free so any module (profiler,
inference, retrieval, …) can import it without creating a cycle.
"""

from .console import Console, console, quiet_native_stderr
from .state import SetupState, load_state, save_state, state_path

__all__ = [
    "Console",
    "SetupState",
    "console",
    "load_state",
    "quiet_native_stderr",
    "save_state",
    "state_path",
]
