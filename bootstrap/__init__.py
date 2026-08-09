"""Setup — the one-time preparation pass.

One command that profiles the machine, measures it, provisions everything it
needs and tunes itself against what it measured. Everything a session needs is
decided here and written to ``data/setup.json``.
"""

from .setup_flow import run_setup

__all__ = ["run_setup"]
