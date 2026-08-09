"""Interface Layer — the front-ends over one shared session.

  * **Web UI** — a single-file page served by the loopback API. What
    ``aria run`` opens.
  * **Loopback HTTP API** — bound to 127.0.0.1 only and token-authenticated,
    which is what keeps an assistant that can read files and run commands
    unreachable from anywhere else.
  * **Terminal REPL** — the same session, for people who live in a shell.

All three drive the same :class:`AriaSession`, including its approval flow: an
action that changes the machine stops until a front-end answers for the user.

Public entry points:

    from interface import AriaSession, serve
"""

from .api import serve
from .session import AriaSession

__all__ = ["AriaSession", "serve"]
