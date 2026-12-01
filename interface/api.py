"""Loopback HTTP API — the transport behind the local web UI.

Bound to the loopback interface only and authenticated with a locally generated
session token, so nothing outside this machine can reach an assistant that can
read the filesystem and run commands.

Both invariants are enforced structurally here:

  * **Loopback only** — the bind host is validated against a loopback allow-list
    before the socket is created; anything else raises. There is no flag that can
    expose this server to the network.
  * **Token auth** — a token is generated per run with ``secrets`` and required on
    every `/api/*` request (Bearer header or `?token=`), compared with
    ``secrets.compare_digest``. Unauthenticated requests get 401.
  * **Host allow-list** — every request's ``Host`` header must itself name a
    loopback address. Binding to loopback is not sufficient on its own: a browser
    on this machine will happily connect to a hostname an attacker has rebound to
    127.0.0.1 (DNS rebinding), and the UI route hands out the session token
    without auth so the local UI can bootstrap itself. Validating ``Host`` is what
    keeps that token reachable only from a genuinely local origin.

Built on the standard library (``http.server``) — no web framework, nothing new
to audit, consistent with the project's minimal-dependency design. Streaming uses
Server-Sent Events over a chunked response.

API: submit a request (streaming or not), approve or reject an action the
assistant proposed, cancel, reset, read status, re-provision.
"""

from __future__ import annotations

import json
import secrets
import sys
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .session import AriaSession, SessionBusyError

# The ONLY hosts this server may bind to. There is deliberately no way to widen
# this from the CLI — a public bind would expose it to the network.
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Streaming a turn holds one worker for minutes at a time, and an approval must
# be answerable while that is happening. ThreadingHTTPServer already gives a
# thread per request, which is what makes the approval round-trip possible.

_UI_FILE = Path(__file__).with_name("ui.html")


class LoopbackOnlyError(RuntimeError):
    """Raised on any attempt to bind the API to a non-loopback interface."""


def _check_loopback(host: str) -> None:
    if host not in _LOOPBACK_HOSTS:
        raise LoopbackOnlyError(
            f"Refusing to bind the ARIA API to '{host}'. The local API is "
            "loopback-only by design; it must never be reachable from "
            "outside this machine.")


def _host_header_is_local(raw: str) -> bool:
    """True if a request's ``Host`` header names a loopback address.

    Anti-DNS-rebinding: a hostname the attacker controls can resolve to
    127.0.0.1, letting a page they serve talk to this server as same-origin.
    Only the names in the loopback allow-list are accepted; the port is ignored.
    A missing Host header is rejected — every HTTP/1.1 client sends one.
    """
    if not raw:
        return False
    host = raw.strip()
    if host.startswith("["):                      # bracketed IPv6, e.g. [::1]:8765
        host = host[1:].split("]", 1)[0]
    elif host.count(":") == 1:                    # host:port
        host = host.split(":", 1)[0]
    return host in _LOOPBACK_HOSTS


class _Handler(BaseHTTPRequestHandler):
    server_version = "ARIA/1.0"
    protocol_version = "HTTP/1.1"

    # -------------------------------------------------------------- plumbing
    def log_message(self, fmt, *args):  # local-only, quiet by default
        if self.server.verbose:            # type: ignore[attr-defined]
            sys.stderr.write("[api] " + (fmt % args) + "\n")

    def _authorized(self, query: dict) -> bool:
        expected = self.server.token                    # type: ignore[attr-defined]
        header = self.headers.get("Authorization", "")
        supplied = ""
        if header.startswith("Bearer "):
            supplied = header[7:].strip()
        elif "token" in query:
            supplied = query["token"][0]
        return bool(supplied) and secrets.compare_digest(supplied, expected)

    def _send_json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 2**20:
                self.close_connection = True
                return {}
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            return payload if isinstance(payload, dict) else {}
        except (ValueError, UnicodeDecodeError):
            return {}

    def _local_origin(self) -> bool:
        """Reject requests whose Host header is not a loopback name (403)."""
        if _host_header_is_local(self.headers.get("Host", "")):
            return True
        self._send_json(
            {"error": "forbidden: this API only accepts requests addressed to "
                      "localhost only"}, 403)
        return False

    # ------------------------------------------------------------------ GET
    def do_GET(self) -> None:
        if not self._local_origin():
            return
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        path = parsed.path

        if path in ("/", "/index.html"):
            return self._send_ui()
        if path == "/api/health":                        # unauthenticated liveness
            return self._send_json({"ok": True, "service": "aria"})
        if not self._authorized(query):
            return self._send_json({"error": "unauthorized: missing or bad token"}, 401)
        if path == "/api/status":
            return self._send_json(self.session.status())
        if path == "/api/pending":
            return self._send_json({"pending": self.session.pending_approvals()})
        if path == "/api/history":
            return self._send_json({"history": [
                {"user": u, "assistant": a} for u, a in self.session.history]})
        return self._send_json({"error": f"not found: {path}"}, 404)

    # ----------------------------------------------------------------- POST
    def do_POST(self) -> None:
        if not self._local_origin():
            return
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        path = parsed.path
        if not self._authorized(query):
            return self._send_json({"error": "unauthorized: missing or bad token"}, 401)

        if path == "/api/ask":
            payload = self._read_json()
            q = payload.get("query")
            if not isinstance(q, str) or not (q := q.strip()):
                return self._send_json({"error": "missing 'query'"}, 400)
            try:
                return self._send_json(self.session.ask(q))
            except SessionBusyError as exc:
                return self._send_json({"error": str(exc)}, 409)
        if path == "/api/ask/stream":
            payload = self._read_json()
            q = payload.get("query")
            if not isinstance(q, str) or not (q := q.strip()):
                return self._send_json({"error": "missing 'query'"}, 400)
            return self._stream_answer(q)
        if path == "/api/approve":
            # Answers an approval request raised by a turn that is still in
            # flight on another thread. Arrives as its own request precisely so
            # it can be served while the streaming response is blocked.
            payload = self._read_json()
            request_id = payload.get("id")
            approved = payload.get("approved")
            if type(approved) is not bool:
                return self._send_json({"error": "approved must be true or false"}, 400)
            if not isinstance(request_id, str) or not (request_id := request_id.strip()):
                return self._send_json({"error": "missing 'id'"}, 400)
            if not self.session.resolve_approval(request_id, approved):
                return self._send_json(
                    {"error": "no pending approval with that id (it may have "
                              "timed out or the turn was cancelled)"}, 409)
            return self._send_json({"id": request_id, "approved": approved})
        if path == "/api/cancel":
            self.session.cancel()
            return self._send_json({"cancelled": True})
        if path == "/api/reset":
            try:
                self.session.reset()
            except SessionBusyError as exc:
                return self._send_json({"error": str(exc)}, 409)
            return self._send_json({"reset": True})
        if path == "/api/reprovision":
            return self._send_json(self.session.reprovision())
        return self._send_json({"error": f"not found: {path}"}, 404)

    # -------------------------------------------------------------- streaming
    def _stream_answer(self, query: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit(event: dict) -> None:
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.flush()

        try:
            with closing(self.session.ask_stream(query)) as stream:
                for ev in stream:
                    emit(ev)
        except SessionBusyError as exc:
            emit({"type": "error", "message": str(exc)})
        except (BrokenPipeError, ConnectionResetError):
            # Closing this stream cancels its own worker before releasing it.
            return
        except Exception as exc:
            emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        emit({"type": "done"})

    # -------------------------------------------------------------------- UI
    def _send_ui(self) -> None:
        try:
            body = _UI_FILE.read_bytes()
        except OSError:
            return self._send_json({"error": "UI not available"}, 404)
        # The token is injected so the local UI can call the API without the user
        # pasting it. It never leaves this machine (loopback-only server).
        body = body.replace(b"__ARIA_TOKEN__",
                            self.server.token.encode())      # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @property
    def session(self) -> AriaSession:
        return self.server.session                        # type: ignore[attr-defined]


class _ApiServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, handler, *, session: AriaSession, token: str, verbose: bool):
        super().__init__(addr, handler)
        self.session = session
        self.token = token
        self.verbose = verbose


def serve(
    session: AriaSession,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str | None = None,
    verbose: bool = False,
    open_browser: bool = False,
    announce=None,
) -> None:
    """Start the loopback API (blocking). Refuses any non-loopback bind.

    ``announce`` receives the tokenized URL once the socket is bound, so the
    caller decides how (and whether) to print it.
    """
    _check_loopback(host)
    token = token or secrets.token_urlsafe(24)
    httpd = _ApiServer((host, port), _Handler, session=session, token=token,
                       verbose=verbose)
    url = f"http://{host}:{port}/?token={token}"
    if announce:
        announce(url)
    if open_browser:
        threading.Timer(0.5, lambda: _open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print(file=sys.stderr)
    finally:
        httpd.server_close()
        session.close()


def _open(url: str) -> None:
    try:
        import webbrowser

        webbrowser.open(url)
    except Exception:
        pass
