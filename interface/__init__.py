"""Interface Layer (Architecture §27, Build Order Phase 7).

Three interchangeable local front-ends over the same Orchestrator core:

  * **CLI** — `agent` (one-shot) and `chat` (interactive REPL), for scripted and
    terminal use.
  * **Loopback HTTP API** — bound to 127.0.0.1 only, token-authenticated, for
    editor/IDE integration. It never binds to a public interface (§27, §29).
  * **Optional local UI** — a single-file web app served by that API.

All three are local processes; none performs external network I/O (§27).

Public entry points:

    from interface import AriaSession, serve
"""

from .session import AriaSession
from .api import serve

__all__ = ["AriaSession", "serve"]
