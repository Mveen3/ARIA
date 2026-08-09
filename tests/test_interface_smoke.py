"""Phase 7 smoke tests — Interface Layer contracts & security invariants.

The security-critical checks run without a model (fast, CI-safe) against a fake
session: the API must bind **loopback only** and must **reject unauthenticated
requests** (§27, §29). The API contract (§27) — submit streaming/non-streaming,
cancel, status, re-provision — is exercised over a real HTTP server on 127.0.0.1
with a stub session, so the routing/auth/streaming logic is covered without
loading the 1.8 GB model.

Run:  python -m pytest tests/ -q
"""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from interface.api import LoopbackOnlyError, _ApiServer, _check_loopback, _Handler


# ---------------------------------------------------- loopback-only (§27,§29)
@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_hosts_allowed(host):
    _check_loopback(host)          # must not raise


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "example.com", ""])
def test_non_loopback_hosts_refused(host):
    """There must be no way to expose the API beyond this machine."""
    with pytest.raises(LoopbackOnlyError):
        _check_loopback(host)


# ------------------------------------------------------------- stub session
class _StubSession:
    """Implements just the surface the API touches — no model, no sandbox."""

    def __init__(self):
        self.history = []
        self.cancelled = False
        self.reset_called = False

    def status(self):
        return {"capability_class": "C0", "model": {"tier": "M"}, "tools": ["retrieve"]}

    def ask(self, query):
        self.history.append((query, f"answer to {query}"))
        return {"answer": f"answer to {query}", "stopped_reason": "final", "steps": []}

    def ask_stream(self, query):
        yield {"type": "grounding", "sources": ["a.py:1-2"], "count": 1}
        yield {"type": "token", "text": "hi", "step": 1}
        yield {"type": "final", "answer": f"answer to {query}", "step": 1}
        self.history.append((query, f"answer to {query}"))

    def cancel(self):
        self.cancelled = True

    def reset(self):
        self.reset_called = True
        self.history.clear()

    def reprovision(self):
        return {"plan_version": "prov-test", "note": "ok"}

    def close(self):
        pass


@pytest.fixture()
def api():
    session = _StubSession()
    token = "test-token-abc"
    httpd = _ApiServer(("127.0.0.1", 0), _Handler, session=session, token=token,
                       verbose=False)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}", token, session
    httpd.shutdown()
    httpd.server_close()


def _get(url, token=None):
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.status, json.loads(r.read())


def _post(url, token=None, payload=None):
    data = json.dumps(payload or {}).encode()
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=15) as r:
        return r.status, json.loads(r.read())


# ------------------------------------------------------------- token auth
def test_health_is_unauthenticated(api):
    base, _, _ = api
    status, body = _get(f"{base}/api/health")
    assert status == 200 and body["ok"] is True


def test_api_requires_token(api):
    base, _, _ = api
    for url in (f"{base}/api/status", f"{base}/api/history"):
        with pytest.raises(urllib.error.HTTPError) as exc:
            _get(url)
        assert exc.value.code == 401


def test_api_rejects_wrong_token(api):
    base, _, _ = api
    with pytest.raises(urllib.error.HTTPError) as exc:
        _get(f"{base}/api/status", token="not-the-token")
    assert exc.value.code == 401


def test_token_via_query_string_works(api):
    base, token, _ = api
    status, body = _get(f"{base}/api/status?token={token}")
    assert status == 200 and body["capability_class"] == "C0"


# ------------------------------------------------------ API contract (§27)
def test_status_reports_plan_and_class(api):
    base, token, _ = api
    status, body = _get(f"{base}/api/status", token)
    assert status == 200
    assert "capability_class" in body and "model" in body and "tools" in body


def test_submit_non_streaming(api):
    base, token, session = api
    status, body = _post(f"{base}/api/ask", token, {"query": "hello"})
    assert status == 200 and body["answer"] == "answer to hello"
    assert session.history and session.history[0][0] == "hello"


def test_submit_missing_query_is_400(api):
    base, token, _ = api
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(f"{base}/api/ask", token, {})
    assert exc.value.code == 400


def test_submit_streaming_emits_events(api):
    base, token, _ = api
    req = urllib.request.Request(f"{base}/api/ask/stream",
                                 data=json.dumps({"query": "hi"}).encode(),
                                 method="POST")
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Content-Type", "application/json")
    events = []
    with urllib.request.urlopen(req, timeout=10) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data:"):
                events.append(json.loads(line[5:]))
    kinds = [e["type"] for e in events]
    assert "grounding" in kinds and "final" in kinds and kinds[-1] == "done"


def test_cancel_reset_reprovision(api):
    base, token, session = api
    assert _post(f"{base}/api/cancel", token)[1]["cancelled"] is True
    assert session.cancelled is True
    assert _post(f"{base}/api/reset", token)[1]["reset"] is True
    assert session.reset_called is True
    assert _post(f"{base}/api/reprovision", token)[1]["plan_version"] == "prov-test"


def test_unknown_route_is_404(api):
    base, token, _ = api
    with pytest.raises(urllib.error.HTTPError) as exc:
        _get(f"{base}/api/nope", token)
    assert exc.value.code == 404


# ------------------------------------------------------------------ local UI
def test_ui_is_served_with_token_and_no_external_refs(api):
    base, token, _ = api
    req = urllib.request.Request(base + "/")
    with urllib.request.urlopen(req, timeout=5) as r:
        html = r.read().decode()
    assert r.status == 200
    assert token in html                      # token injected for the local UI
    assert "__ARIA_TOKEN__" not in html       # placeholder fully replaced
    # Zero-egress: the UI must not pull anything from the network.
    for marker in ("src=\"http", "href=\"http", "cdn.", "googleapis"):
        assert marker not in html


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
