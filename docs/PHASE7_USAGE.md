# ARIA Phase 7 — Interface Layer: Usage & Expected Behaviour

Operator guide for **Phase 7**: the **Interface Layer**. Three interchangeable
local front-ends over the same assistant core — an interactive terminal chat, a
loopback HTTP API, and a local web UI. This is the phase that makes ARIA feel
like an app rather than a command.

> **All local, all the time.** The API binds to **127.0.0.1 only** (there is no
> flag that can expose it), is **token-authenticated**, and the web UI makes zero
> external requests. Nothing leaves your machine.

---

## 1. Interactive chat (terminal)

```bash
conda activate aria
python cli.py chat
```

A multi-turn conversation with memory. Slash-commands:

| Command | Effect |
|---|---|
| `/plan` | Show the full Session Plan + Capability Class as JSON |
| `/tools` | List the available tools |
| `/reset` | Clear the conversation (model stays loaded) |
| `/verbose` | Toggle raw reasoning tokens |
| `/help`, `/exit` | Help, quit |
| **Ctrl-C** | Cancel the *current answer* (doesn't kill the session) |

```
you › What is the Prefix-KV cache for?
aria ›
  ⁂ grounded on 4 chunk(s): inference/prefix_kv.py:1-27, inference/models.py:82-87…
  The Prefix-KV cache caches the KV tensors for the stable prefix, keyed by a
  content hash, so the large prefix isn't recomputed on every step…
```

## 2. Web UI + HTTP API

```bash
python cli.py serve --open        # starts the API and opens the UI
```

Prints something like:

```
[api] ARIA listening on http://127.0.0.1:8765 (loopback only)
[api] token: 3n8Kq…
[api] open the UI:  http://127.0.0.1:8765/?token=3n8Kq…
```

Open that URL. The UI shows your Capability Class, model tier, context, index, and
sandbox status in the header; streams answers live; displays grounding sources and
tool calls inline; and has Cancel / New-chat buttons. It adapts to your system's
light/dark theme.

### Flags

| Flag | Effect |
|---|---|
| `--port N` | Port (default 8765). |
| `--host H` | Bind host — **loopback addresses only**; anything else is refused. |
| `--token T` | Use a fixed token instead of generating one (handy for scripts). |
| `--open` | Open the UI in your browser. |
| `--index` / `--workspace` / `--max-steps` | Same session options as `agent`. |
| `--no-exec` / `--no-write` / `--no-ground` | Disable code exec / writes / auto-retrieval. |

### API endpoints (§27 contract)

All `/api/*` calls need `Authorization: Bearer <token>` (or `?token=…`).

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness (the only unauthenticated route). |
| GET | `/api/status` | Session Plan + Capability Class, for display. |
| GET | `/api/history` | Current conversation. |
| POST | `/api/ask` | Submit a request, non-streaming → `{answer, steps, …}`. |
| POST | `/api/ask/stream` | Submit a request, **streaming** (SSE events). |
| POST | `/api/cancel` | Cancel the in-flight request. |
| POST | `/api/reset` | Clear conversation state. |
| POST | `/api/reprovision` | Request a re-provision (re-pins the Provisioning Plan). |

Example:

```bash
TOKEN=…   # from the serve output
curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8765/api/status | python -m json.tool

curl -s -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"query":"What is the Capability Class used for?"}' \
  http://127.0.0.1:8765/api/ask
```

Streaming events have `type`: `grounding`, `token`, `tool_call`, `observation`,
`watchdog`, `final`, `cancelled`, `limit`, `error`, then `done`.

---

## 3. Expected behaviour on your machine

Verified on your host:

- **Auth is enforced:** no token or a wrong token → **HTTP 401**; correct token →
  200.
- **Public binds are refused:** `--host 0.0.0.0` (or a LAN IP) exits with an error
  rather than starting. The API can only ever be reached from this machine.
- **Status** reports class C0, tier M (Qwen2.5 3B), ctx 2048, 4 threads, your
  budgets, tools, and sandbox state.
- **Streaming works:** grounding → tokens → final → done.
- **Conversation memory works:** ask it to remember a number, then ask what it
  was — it recalls correctly.
- **UI is fully self-contained:** no external scripts, fonts, or images.

### Memory watchdog is now live

The Phase-3 Memory Watchdog (§17) finally supervises real turns here. If free RAM
drops, you'll see it act before a turn:

```
  ⚠ watchdog: trim_context — below 20% of assistant budget free
```

Escalation order: trim conversation → evict the Prefix-KV cache → refuse the turn
and ask for a re-plan. On a healthy machine you'll never see it.

---

## 4. Self-test

```bash
conda activate aria
python -m pytest tests/ -q      # Phases 1–7 (74 tests)
```

The interface tests use a stub session, so they run fast and don't need the model.

---

## 5. What's left

**Phase 8 — optional extensions**, each gated by Capability Class and measured
benefit: speculative decoding, task adapters, HyDE / multi-hop retrieval, and the
iGPU (Vulkan) backend for faster prefill on your Radeon 740M.
