# ARIA Phase 6 — Orchestration Layer: Usage & Expected Behaviour

Operator guide for **Phase 6**: the **Orchestration Layer**. This is where ARIA
becomes a *usable assistant* — a bounded reason–act (ReAct) loop that ties the
model (Phase 4), retrieval (Phase 5), and a set of **sandboxed tools** together.
The model reasons, calls a tool, observes the result, and repeats until it
answers.

> **What Phase 6 does.** `agent` runs your query through the loop: the model can
> call `retrieve` (your knowledge base), `read_file` / `list_dir` / `code_search`
> (read-only, scope-confined), and `write_file` / `run_code` / `run_shell`
> (side-effecting, run inside an **OS-enforced sandbox**). Everything stays local.

> **Security boundary.** Every side-effecting tool runs inside **bubblewrap**:
> no network, the workspace is the only writable path, resource-limited, host
> untouched. This is OS-enforced isolation (namespaces), not a working-directory
> convention.

---

## 1. Run the agent

```bash
conda activate aria

# Ask a question — the model retrieves from your index and answers with citations
python cli.py agent "How does the memory watchdog decide when to re-plan?"

# Give it a task that needs code execution (sandboxed)
python cli.py agent "Compute the 20th Fibonacci number by running Python."

# Full JSON trace of the reasoning + tool calls
python cli.py agent "List the Python files in the retrieval package." --json
```

The **final answer** prints to stdout (pipeable); the **reasoning trace** (tokens,
tool calls, observations) streams to stderr, so you can watch it think.

### Flags

| Flag | Effect |
|---|---|
| `--index NAME` | Knowledge-base index used for grounding + the `retrieve` tool (default `aria`). |
| `--workspace DIR` | Writable/executable sandbox workspace (default `workspace/`). |
| `--max-steps N` | Max reason–act steps per turn (default 6). |
| `--no-exec` | Disable `run_code`/`run_shell` (they're **on by default** on your machine). |
| `--no-write` | Disable `write_file`. |
| `--no-ground` | Skip automatic retrieval; let the model decide to call `retrieve`. |
| `-v` / `--verbose` | Stream the model's raw reasoning tokens to stderr. |
| `--json` | Emit the full structured trace. |

### Automatic grounding

For knowledge questions the Orchestrator **retrieves first** and puts the chunks
in the prompt's stable prefix (§9) — it doesn't rely on the model choosing to call
`retrieve`, which a 3B model often skips (answering from memory instead). You'll
see which sources it grounded on:

```
  ⁂ grounded on 4 chunk(s): resource_manager/watchdog.py:1-28, docs/PHASE3_TECHNICAL.md:152-208 …
```

Self-contained tasks ("compute…", "run this…") skip grounding automatically.

---

## 2. Your machine's configuration

From your Phase-6 setup choices:

- **Workspace:** `workspace/` — the *only* place `write_file` and `run_code` may
  create files or execute. Nothing else on your disk is writable to the agent.
- **Read scope:** the project + your indexed folders are readable (so the agent
  can answer over your code/docs), but never writable.
- **Code execution:** **enabled by default** (you chose this) — fully sandboxed:
  no network, workspace-only, CPU/memory/time-limited.
- **Sandbox:** bubblewrap (already on your system), with unprivileged user
  namespaces — real OS isolation.

---

## 3. Expected behaviour

**A retrieval question:**

```
$ python cli.py agent "What does the Index Compatibility Guard do?"
[agent] class C0 · tier M · tools: retrieve, read_file, list_dir, code_search,
        write_file, run_code, run_shell · workspace: …/workspace
[agent] sandbox: bwrap (network=deny, workspace-only writes) · code-exec ON
  → tool: retrieve(query='Index Compatibility Guard')
  ← retrieve [ok]: [1] retrieval/guard.py:1-20 …
The Index Compatibility Guard ensures an index's schema and embedding-model
identity match the current Provisioning Plan, blocking retrieval if they don't.
```

**A code task:**

```
$ python cli.py agent "Compute the sum of squares from 1 to 20 by running code."
  → tool: run_code(code='print(sum(i*i for i in range(1,21)))')
  ← run_code [ok]: 2870
The sum of squares from 1 to 20 is 2870.
```

### How to read it

- **The model chose the tool.** Nothing is hard-wired — the ReAct loop lets the
  model decide to call `retrieve` for a knowledge question or `run_code` for a
  computation, observe the result, and then answer. This is the agent behaving.

- **`run_code` output is real.** The `2870` came from Python actually executing
  inside the sandbox — with no network, confined to the workspace, killed if it
  runs too long. Try asking it to open a network socket or write outside the
  workspace: it can't (the OS blocks it, and the host is never touched).

- **Bounded loop.** The agent takes at most `--max-steps` tool steps before it
  must answer, so it can't spin forever. A small (3B) model is occasionally
  verbose or needs a retry (e.g. it learns to `print()` results) — that's normal
  at this tier; a larger tier on a stronger machine is crisper.

- **Task steering (§25).** Coding questions run the model cooler (more
  deterministic) than open-ended synthesis; document questions are steered to
  answer strictly from retrieved context and cite sources.

### Verifying the sandbox yourself

```bash
python cli.py agent "Run shell: try to curl example.com, then print done." --max-steps 2
# → the network attempt fails inside the sandbox; the host is unaffected.
```

---

## 4. Self-test

```bash
conda activate aria
python -m pytest tests/ -q      # Phases 1–6; sandbox tests skip if bwrap is absent
```

---

## 5. What's left (later phases)

- **Phase 7 (Interfaces):** the loopback HTTP API and optional local UI over this
  same orchestrator core (the CLI `agent` is the first front-end).
- **Phase 8 (Extensions):** speculative decoding, task adapters, HyDE / multi-hop
  retrieval, and the iGPU/Vulkan backend — each gated by Capability Class and
  measured benefit.
