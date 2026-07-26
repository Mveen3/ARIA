# ARIA Phase 6 — Orchestration Layer: Technical Explanation

What Phase 6 implements and why. Section numbers (`§n`) refer to
`Ref_Matarials/ARIA_Architecture.md`.

Phase 6 is **Build Order step 6** (§32):

> *Orchestration Layer → bounded reason–act loop with the `retrieve` tool, then
> file/search/exec tools inside the OS-enforced Execution Sandbox, then task
> steering.*

At the end of this phase the spec promises "a usable local assistant" — and that
is what `python cli.py agent "…"` now is.

---

## 1. The shape of it

Compose inference (Phase 4), retrieval (Phase 5), and a bounded tool set into
behavior via a reason–act loop (§25): the model reasons, optionally calls a tool,
observes the result, and repeats until a final answer or the per-turn step limit.
Every model-proposed side effect crosses an **OS-enforced sandbox** — the trust
boundary between model output and the host (§26, §29).

---

## 2. Code map

```
orchestration/
├── sandbox.py         # Execution Sandbox — bubblewrap OS isolation (§26, §29)
├── tools.py           # Tool Registry + the bounded tool set (§26)
├── task_steering.py   # task profiles → system instruction + decoding policy (§25)
├── orchestrator.py    # the bounded reason–act loop (§25)
└── models.py          # ToolSpec, ToolResult, AgentStep, AgentResult
```

---

## 3. Execution Sandbox (`sandbox.py`, §26, §29) — the security boundary

"All code and shell execution and all file-writing side effects pass through
operating-system-enforced isolation, not a convention or a working-directory
constraint." On Linux this is realized with **bubblewrap** (unprivileged user
namespaces). Each sandboxed command runs with:

- **filesystem confinement** — a fresh tmpfs root; only the approved workspace is
  bind-mounted read-write; approved read-roots are bind-mounted read-only;
  everything else is simply absent. A write to any path outside the workspace
  lands in the throwaway overlay and never touches the host (verified: a
  sandboxed `open('/…/cli.py','w')` leaves the real file byte-identical).
- **default-deny network** — `--unshare-all` unshares the network namespace, so
  there is no route out (a socket connect raises "Network is unreachable").
- **PID/IPC/UTS isolation** — the child cannot see or signal host processes.
- **resource limits** — CPU seconds, address space, file size, and process count
  via `ulimit` applied *inside* the sandbox, plus a wall-clock timeout on the
  parent. (A subtle but important detail: setting `RLIMIT_NPROC` on the bwrap
  *parent* breaks namespace creation, because that limit counts the user's
  host-wide processes — so limits are applied inside the namespaced UID via a
  tiny `sh` wrapper that `exec`s the real command.)
- **captured stdout/stderr**, returned as a `SandboxResult`.

**Invariant (§26, §33.6):** no side effect escapes this policy. If bubblewrap is
absent, side-effecting tools are *refused* (`SandboxUnavailableError`) rather than
run unsandboxed — the boundary is never silently dropped.

---

## 4. Tool Registry (`tools.py`, §26)

The bounded tool set, each with a name, argument schema, capability scope, and
side-effect declaration:

| Tool | Scope | Side effect | How it's confined |
|---|---|---|---|
| `retrieve` | knowledge base | none | Phase 5 retriever |
| `read_file` | read-roots | none | realpath must stay under a read-root |
| `list_dir` / `code_search` | read-roots | none | same read-scope confinement |
| `write_file` | workspace | filesystem | **runs through the sandbox** (workspace-only) |
| `run_code` / `run_shell` | sandbox | process | **runs through the sandbox** |

The split is deliberate: **read-only tools have no side effect**, so they run
in-process with strict path confinement (realpath under a read-root; escapes
rejected). **Every side-effecting tool executes through the sandbox**, which is
what satisfies §33.6 ("every tool side effect is confined by the OS-enforced
sandbox"). Side-effecting tools are also **capability-gated**: `allow_exec` /
`allow_write` decide whether they are even registered (per the Session Plan's
class gate, or an explicit operator override).

Dispatch never lets a tool crash the loop: unknown tools, bad arguments, and tool
exceptions all come back as a clean error observation the model can recover from.

---

## 5. Task steering (`task_steering.py`, §25)

Per turn, a task profile is selected from query intent (and whether retrieved
context is present): **grounded-coding**, **faithful-document-answer**,
**long-form-synthesis**, or **general**. Each profile chooses a system-instruction
fragment *and* a decoding policy — coding runs cool (temp 0.2, deterministic),
synthesis runs warmer (0.5). On C0 there are no task adapters, so this prompt- and
decoding-based steering is the whole mechanism (§21); adapters would hot-swap
here on higher classes without any interface change.

---

## 6. Orchestrator (`orchestrator.py`, §25)

The bounded reason–act loop:

0. **Ground the query (§9 steps 3–4).** The Orchestrator — not the model —
   decides whether external knowledge is needed, retrieves the top chunks, and
   places them in the **stable prefix**. This matters: §9 says the stable prefix
   is "system instructions, tool schema, retrieved context", and relying on a 3B
   model to *choose* to call `retrieve` proved unreliable in practice (it would
   answer knowledge questions from parametric memory, confidently and wrongly).
   Self-contained work (compute/run/convert) skips retrieval so a FizzBuzz task
   doesn't drag in irrelevant context, and **conversational** queries ("what
   number did I say?") skip it too — grounding those injects noise and can make
   the model deny something it was just told, since the answer is already in the
   conversation history. The retrieved-context block is explicitly framed as a
   *reference, not a restriction*, for the same reason. The `retrieve` tool stays available for the
   model to dig further, and `--no-ground` restores pure model-driven retrieval.
1. Select the task profile and configure sampling (retrieved context steers the
   profile toward faithful-document-answer).
2. Build the prompt as **stable prefix** (system instructions + tool schema +
   retrieved context) + **volatile suffix** (the conversation so far). The prefix
   is unchanged across every step of the turn, so the Phase-4 **Prefix-KV cache**
   restores it instead of re-prefilling the tool schema and context each step
   (§18) — the exact reuse the split was designed for.
3. Generate, stopping at `</tool_call>` or the ChatML turn end.
4. Parse the output: if it contains a `<tool_call>{…}</tool_call>` block, extract
   `name`/`arguments` (leniently — some models put arguments at the top level),
   dispatch the tool, and feed the result back as a `<tool_response>` turn; else
   it's the final answer.
5. Repeat up to `max_steps`, then stop (bounded — the loop can't spin forever).

Tool-calling uses the Hermes/Qwen convention the model was trained on. Stopping
generation at `</tool_call>` is what prevents the model from *hallucinating* the
observation: the real tool runs, and its real output becomes the next turn.

`run_stream()` yields typed events (`token` / `tool_call` / `observation` /
`final` / `limit`) so the CLI streams the reasoning trace to stderr while stdout
receives only the clean final answer.

---

## 7. How this satisfies the Phase-6 acceptance bar

| Requirement (§25–§26, §29, §33) | Where it's met |
|---|---|
| Bounded reason–act loop over inference/retrieval/tools | `orchestrator.py`; `test_react_loop_*` |
| Stable-prefix / volatile-suffix (enables Prefix-KV reuse) | `_build_system` / `_build_suffix` |
| `retrieve` tool, then file/search tools | `tools.py`; verified live (RAG answer) |
| Exec/write tools inside OS-enforced sandbox (§33.6) | `sandbox.py`; `test_sandbox_*` |
| Sandbox denies network by default; always resource-limited | `--unshare-all` + `ulimit`; `test_sandbox_denies_network` |
| No side effect escapes the workspace | ro/rw bind policy; `test_sandbox_leaves_host_untouched` |
| Task steering by intent | `task_steering.py`; `test_task_steering_picks_profiles` |
| Never runs a side effect unsandboxed | `SandboxUnavailableError` guard |

---

## 8. Deliberate limitations (and who fixes them)

- **Small-model rough edges.** At tier M (3B) the agent is occasionally verbose or
  needs a retry (e.g. learning to `print()` a value). That's the model tier, not
  the loop; a larger tier on a stronger machine is crisper — and the machine picks
  the tier, so this scales automatically.
- **No HyDE / multi-hop retrieval or speculative decoding.** Higher-class
  extensions (§21, §24), deferred to Phase 8 behind existing contracts.
- **CLI only.** The loopback HTTP API and optional UI are Phase 7, over this same
  orchestrator core.
- **Memory watchdog not yet wired into the live turn.** The Phase-3 watchdog is a
  complete component; hooking it into the running loop (trim/evict/abort under
  pressure) is a small integration that lands with the API in Phase 7.
