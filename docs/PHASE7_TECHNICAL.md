# ARIA Phase 7 — Interface Layer: Technical Explanation

What Phase 7 implements and why. Section numbers (`§n`) refer to
`Ref_Matarials/ARIA_Architecture.md`.

Phase 7 is **Build Order step 7** (§32):

> *Interface Layer → CLI first, then the loopback HTTP API, then the optional UI.*

---

## 1. The shape of it

"Three interchangeable local front-ends over the same Orchestrator core" (§27).
The key word is **same**: the front-ends must not each grow their own logic, or
they will drift. So Phase 7 introduces a shared session object and makes all three
front-ends thin views over it.

```
interface/
├── session.py   # AriaSession — the shared core (boot, conversation, watchdog)
├── repl.py      # front-end 1: interactive terminal chat
├── api.py       # front-end 2: loopback HTTP API (stdlib http.server)
└── ui.html      # front-end 3: single-file local web UI, served by the API
```

---

## 2. AriaSession (`session.py`) — the shared core

Boots the entire stack **once** (profile → calibration → plans → model → retrieval
→ sandbox → tools → orchestrator) and then serves turns. This matters practically:
loading the 1.8 GB model takes seconds, so a per-request load would make the API
unusable; a long-lived session amortizes it and lets the Prefix-KV cache actually
pay off across turns.

**Conversation state (§25).** The Orchestrator gained `history` support: prior
(user, assistant) turns go in the **volatile suffix**, never the stable prefix, so
adding conversation does not invalidate the cached prefix KV (§18). History is
trimmed to a *fraction* of the planned context (`0.35 × context_length`), keeping
with the fractional-allocation principle — no absolute constant.

**Memory Watchdog, finally live (§17).** Phase 3 built the watchdog and Phase 6
documented it as "not yet wired into a live turn". Here it is: before each turn the
session samples real available RAM and escalates on the §17 ladder —

| Watchdog action | What the session does |
|---|---|
| `TRIM_CONTEXT` | drop half the conversation history |
| `EVICT_KV` | `prefix_cache.evict_all()` + drop all history |
| `ABORT_TURN` / `REPLAN` | refuse the turn with a user-visible reason |

The action is emitted as a `watchdog` event so every front-end can show it. This
closes the last acknowledged gap from Phase 6.

**Concurrency.** A lock enforces one turn at a time; a second concurrent request
gets `SessionBusyError` → HTTP 409, rather than two generations fighting over one
llama.cpp context.

---

## 3. Loopback HTTP API (`api.py`, §27, §29)

> "Bound to the loopback interface only … authenticated with a locally generated
> session token to prevent unintended cross-process access. It never binds to a
> public interface."

Both invariants are enforced **structurally**, not by convention:

- **Loopback-only.** `_check_loopback()` validates the bind host against an
  allow-list (`127.0.0.1`, `localhost`, `::1`) *before* the socket is created, and
  raises `LoopbackOnlyError` otherwise. The CLI exposes `--host`, but any
  non-loopback value is refused — there is deliberately no escape hatch, because
  a public bind would violate §27/§29. Tested in both directions.
- **Token auth.** A per-run token from `secrets.token_urlsafe(24)`, required on
  every `/api/*` route via `Authorization: Bearer` or `?token=`, compared with
  `secrets.compare_digest` (constant-time). Only `/api/health` is unauthenticated,
  and it reveals nothing. Unauthorized → 401.

**Stdlib only.** `http.server.ThreadingHTTPServer` — no FastAPI/uvicorn/starlette/
pydantic. That keeps the dependency surface at zero for this phase, which matters
for a privacy tool: there is less third-party code in the path between the network
socket and the model, and the two security invariants are auditable in ~20 lines.

**Streaming** uses Server-Sent Events over a chunked response, emitting the
orchestrator's event stream verbatim (`grounding`/`token`/`tool_call`/
`observation`/`watchdog`/`final`/`done`). A dropped client (`BrokenPipeError`)
cancels the in-flight turn instead of generating into the void.

**API contract (§27)** — submit (streaming and non-streaming), cancel, query the
Session Plan and Capability Class, request re-provision — is implemented exactly,
plus `history`/`reset` for the UI.

---

## 4. Local UI (`ui.html`, §27 "optional local UI")

A single self-contained file served by the API: no build step, no bundler, no
framework, and — critically — **no external requests**. Fonts are system stacks,
all CSS/JS is inline. A test asserts the served HTML contains no `src="http`/
`href="http`/CDN references, which keeps the zero-egress promise (§28) true of the
UI as well as the backend.

The server injects the session token into the page at request time, so the local
user isn't pasting secrets around; since the server is loopback-only, that token
never crosses the machine boundary.

The UI streams answers, renders grounding sources and tool calls as an inline
trace, supports cancel/new-chat, and shows the live Session Plan in its header —
which is exactly the "query current Session Plan and Capability Class (for
display)" operation the spec lists.

---

## 5. REPL (`repl.py`, §27 "CLI — for scripted and terminal use")

Multi-turn terminal chat over the same session. The notable detail is
**cancellation**: `Ctrl-C` installs a SIGINT handler that calls
`session.cancel()` — cancelling the *turn* while keeping the process, model, and
conversation alive — rather than killing the interpreter. That required
`Orchestrator.cancel()`, which sets a flag checked between steps and forwards to
`InferenceGateway.cancel()` to stop the token loop mid-stream.

---

## 6. How this satisfies the Phase-7 acceptance bar

| Requirement (§27, §29, §33) | Where it's met |
|---|---|
| Three local front-ends over one core | `session.py` + `repl.py`/`api.py`/`ui.html` |
| Loopback-only; never a public interface | `_check_loopback`; `test_non_loopback_hosts_refused` |
| Token-authenticated | `secrets` + `compare_digest`; `test_api_requires_token` |
| Submit streaming + non-streaming | `/api/ask`, `/api/ask/stream`; tested |
| Cancel request | `/api/cancel`, Ctrl-C in REPL; `Orchestrator.cancel()` |
| Query Session Plan + Capability Class | `/api/status`, `/plan`, UI header |
| Request re-provision | `/api/reprovision` |
| No external network I/O from any front-end | stdlib server on loopback; UI has zero external refs (tested) |
| Memory watchdog supervises live turns (§17) | `AriaSession._supervised_turn` |

---

## 7. Deliberate limitations (and who fixes them)

- **Single session per server process.** One model, one conversation — correct for
  a single-user on-device assistant (§2 explicitly excludes multi-user serving).
- **No at-rest encryption of history yet.** §28 lists it as optional; conversation
  currently lives in memory only (nothing is written to disk), so there is no
  at-rest artifact to encrypt in this phase.
- **UI is deliberately minimal.** No markdown rendering or syntax highlighting,
  since both would mean either a bundled library or an external CDN — the latter
  would break zero-egress.
- **Extensions still pending.** Speculative decoding, adapters, HyDE/multi-hop, and
  the iGPU/Vulkan backend are Phase 8, each gated by class and measured benefit.
