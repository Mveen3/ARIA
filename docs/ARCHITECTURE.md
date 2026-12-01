# ARIA — Architecture

ARIA — the *Adaptive Resource Aware Inference Assistant* — is a local assistant
scoped to a single machine. Two commitments shape every decision in this
document, and the name states the second.

**Privacy first.** There is no third-party cloud API anywhere in the system. The
model is a GGUF file on disk, executed in-process by llama.cpp; embeddings are
computed by the same runtime. No API key, no account, no inference provider to
trust. Your files, live system state and conversations are read on the machine
that owns them and never leave it. This is an architectural constraint, not a
configuration flag: no code path sends a prompt, a document or an embedding to a
remote service, because the tree contains no inference-provider client to call.
That is a stronger guarantee than a privacy setting that merely defaults to on.
Public research uses `orchestration/web_tools.py` for public search APIs and bounded page reads.

**Measure the machine, then use all of it.** Every consequential decision —
which device runs the model, which model, how long a context, which optional
features — comes from a measurement taken on this hardware rather than a default
chosen for an average laptop.

The two are causally linked, and that link explains most of what follows.
Privacy forces the model to fit in local memory on whatever hardware the user
happens to own, which is the hard part: a cloud assistant can assume a fixed,
generous machine, while this one must run acceptably on a 4 GiB laptop GPU *and*
on a 32 GiB workstation. A privacy guarantee that produced an unusably slow
assistant would be abandoned within a week, so the resource engineering
described below is what makes the privacy guarantee survivable in daily use.

Setup fetches hash-pinned model artifacts. At answer time, a single web worker can search from a fixed vocabulary derived from the current question. The turn worker collects local diagnostics and starts local inference concurrently. Additional queries and URLs go through approval. Public excerpts enter a synthesis pass with tool execution disabled. The `--offline` option removes the web tools from the session.

This document describes the system as it is. It assumes you have read the
[README](../README.md) and want the engineering underneath.

---

## Contents

1. [System shape](#1-system-shape)
2. [Package layout](#2-package-layout)
3. [Hardware profiling](#3-hardware-profiling)
4. [Calibration](#4-calibration)
5. [Capability class](#5-capability-class)
6. [Resource management](#6-resource-management)
7. [Device selection and placement](#7-device-selection-and-placement)
8. [Inference](#8-inference)
9. [Retrieval](#9-retrieval)
10. [Index freshness](#10-index-freshness)
11. [The orchestration loop](#11-the-orchestration-loop)
12. [The safety boundary](#12-the-safety-boundary)
13. [Session and interfaces](#13-session-and-interfaces)
14. [Self-tuning](#14-self-tuning)
15. [Persistent state](#15-persistent-state)
16. [Failure handling](#16-failure-handling)
17. [Testing strategy](#17-testing-strategy)

---

## 1. System shape

ARIA runs in two phases with a file between them.

```
  setup (once)                              run (every session)
  ────────────                              ───────────────────
  1  hardware profile                       web UI · terminal · HTTP API
  2  calibration under load                            │
  3  resource plan                                AriaSession
  4  model download + measurement                      │
  5  knowledge index                          Orchestrator (reason–act loop)
  6  self-tuning                                 ├── retrieval
        │                                        ├── tools ── safety review
        └────────► data/setup.json ─────────►    └── inference gateway
```

Setup answers *"what can this machine do?"* and records the answer. A session
reads that file and starts in seconds. **No decision made during setup is
re-derived at session start** — the session re-plans only what genuinely floats
with live conditions (context length, feature availability under memory
pressure), and reads the rest.

The data flow is strictly one-directional and each stage's output is an
immutable dataclass:

```
CapabilityProfile → CalibrationRecord → ProvisioningPlan (pinned)
                                      → SessionPlan      (floating)
```

`ProvisioningPlan` is *pinned*: it fixes the embedding model, chunk parameters
and index schema version. Changing it invalidates the index. `SessionPlan` is
*floating*: it re-resolves per session from live memory. A session plan may
never mutate the provisioning plan — this is what guarantees that vectors on
disk are always comparable to vectors computed now.

## 2. Package layout

| package | responsibility |
|---|---|
| `profiler/` | CPU, memory, disk, thermal, GPU detection; and `accelerator.py`, which asks the inference backend which devices it registered |
| `calibration/` | sustained bandwidth and compute under load, thermal derating, roofline throughput estimates |
| `resource_manager/` | fractional memory budget, model tier, context length, device routing, feature resolution, degradation ladder, memory watchdog |
| `inference/` | GGUF backend, model registry with hash verification, prefix-KV cache, streaming gateway, speculative decoding, device selection |
| `retrieval/` | extraction, chunking, dense + sparse indices, RRF fusion, cross-encoder reranking, HyDE, multi-hop, freshness |
| `orchestration/` | the reason–act loop, the tool set, the safety review, the executor, system reports, web tools |
| `interface/` | session, loopback HTTP API, single-file web UI, terminal REPL |
| `bootstrap/` | the setup flow and its menus |
| `runtime/` | console output policy, setup state, path resolution |
| `benchmark/` | self-tuning: measure each optional feature, keep the winners |

Dependencies point one way: `interface → orchestration → {inference, retrieval}
→ resource_manager → calibration → profiler`. `runtime` is a leaf that anything
may import.

## 3. Hardware profiling

`profiler/` answers *what is physically here*, and does so under one rule: it
**never guesses and never crashes**. Detection touches sysfs, `/proc`, and
external tools that may be missing or permission-guarded, so every probe
degrades to an explicit "unknown" rather than a plausible-looking default.

The distinction that matters most is **present** versus **usable**:

- `profiler/cpu.py`, `memory.py`, `disk.py`, `thermal.py`, `gpu.py`, `npu.py`
  report what silicon exists, from sysfs and `lspci`. They set `usable=False`.
- `profiler/backends.py` reports which inference engines are *installed*, by
  import probe (`llama_cpp`, `onnxruntime`, `openvino`) — never by loading them.
- `profiler/profiler.py` is the only place that knows both, so it is the only
  place that promotes a present feature to usable.

A GPU that `lspci` reports but no installed backend can drive is not a GPU you
can use, and the profile says so rather than pretending.

### The accelerator survey

`profiler/accelerator.py` answers a different question: **which devices did ggml
actually register, and how much memory does each have free right now?**

This runs in a **subprocess**, for two reasons:

1. ggml enumerates and *fixes* its device list when the shared library loads, so
   the visible-devices environment variable must be set before the import. A
   parent process that has already imported `llama_cpp` cannot change its mind.
2. Enumeration prints a backend banner directly to file descriptor 2. A child
   process is the clean place to capture it — and the banner carries the `uma`
   flag, which is the reliable way to distinguish an integrated GPU (sharing
   system RAM) from a discrete one (with its own VRAM).

## 4. Calibration

Peak throughput is misleading on a thin-and-light laptop: the first seconds run
at boost clocks, then the chip heats and throttles. `calibration/` measures what
the machine *sustains*.

`sustained_load.py` runs an all-core BLAS matmul for ~30 seconds, sampling
instantaneous GFLOP/s, the hottest thermal zone and current CPU frequency. From
the time series it derives:

- **peak** — best throughput early in the run,
- **sustained** — median over the final window,
- **ratio** — sustained / peak, the number the Resource Manager plans against,
- **throttling_observed** — whether throughput decayed as temperature rose.

`bandwidth.py` measures sustained memory bandwidth directly rather than reading
a spec sheet, because decode throughput is bounded by it.

### Roofline estimates

Calibration runs before any model is loaded, so it cannot time one. It converts
measured host limits into first-order estimates:

```
decode_tok/s   ≈  efficiency · sustained_bandwidth_bytes/s / weight_bytes
prefill_tok/s  ≈  efficiency · peak_FLOP/s / (2 · params)
```

Decode is **memory-bound** — generating one token streams the entire quantized
weight set through the memory controller once. Prefill is **compute-bound** —
one forward pass costs about 2·params FLOPs per token.

Every number produced here carries `measured=False`. That flag is load-bearing:
an unmeasured roofline is never allowed to veto anything. Both the tier chooser
and the context chooser ignore their throughput inputs until a real measurement
exists, because a CPU-derived estimate is wrong by an order of magnitude on a
GPU machine.

## 5. Capability class

`C0`–`C3`, from two axes:

- **RAM**, a hard axis — it bounds model size and how many components can be
  resident at once.
- **Compute units** — physical cores plus a credit for a usable GPU: 8 for a
  card with ≥6 GiB VRAM, 6 below that, 2 for an integrated GPU.

The GPU credit exists because core count alone is a poor proxy for token
generation speed. A 6-core laptop with a 4 GiB discrete GPU decodes at 64 tok/s;
scored on cores it would land at the floor with every optional feature disabled.

The class is *provisional* after profiling and **finalized by calibration**
against measured decode throughput. It sizes ambitions; it does not directly
gate features (see §6).

## 6. Resource management

### Fractional memory budget

Every memory value derives from a fraction of a detected total. No absolute
constant appears in core logic.

```
reserve   = max(min(4 GB, RAM / 2), 25% of RAM)          left for the OS and your apps
B         = min(available, total − reserve)            the assistant's budget
  generation      60% of B                 model weights and runtime buffers
  KV cache        22% of B                 the context working set
  encoder         10% of B                 embedder and reranker
  retrieval cache  3% of B                 hot vectors and postings
  orchestrator     5% of B
```

One deliberate exception: **model choice is planned against total memory, not
available memory.** Which model to download is a fact about the machine and must
be stable between runs; resolving it against live free RAM makes a browser open
during setup permanently select a smaller model.

### Feature resolution

Features are not gated on the class letter. Each is resolved from the resource it
actually consumes (`resource_manager/features.py`), and every verdict carries its
reason — which is what `cli.py status` prints.

| feature | the fact that decides it |
|---|---|
| cross-encoder reranking | the encoder budget fits alongside the model, and one is pinned |
| speculative decoding | draft + target both fit the generation budget |
| HyDE, multi-hop | 12–64 expansion tokens, scaled to decode speed and subject to measured benefit |
| code execution | permitted; the safety layer, not a class letter, is the control |
| task adapters | an adapter is manifested for this model |
| web access | permitted |

### Degradation ladder

When a plan does not fit, `resource_manager/degradation.py` steps down in a
fixed order and re-plans rather than failing:

1. Select a smaller context that fits the KV budget.
2. If necessary, select a smaller model and recompute device placement and feature budgets.
3. If even the smallest working configuration exceeds available RAM, report how much memory is available.

The ladder is driven by the **hard memory-fit constraint**. A missed *latency*
target is recorded as `degraded=True` with a reason but does not walk the ladder
— stripping a working plan over an estimate would be wrong. Memory fit is not an
estimate, so it does.

### Memory watchdog

`resource_manager/watchdog.py` supervises live sessions. Before each turn the
session samples available memory and the watchdog escalates: trim the
conversation → evict the prefix-KV cache → re-plan → refuse the turn.

Two properties are deliberate:

- **The baseline is taken after the stack is resident.** Measured against the
  planning snapshot, the watchdog would read ARIA's own model and index as a
  multi-gigabyte loss and refuse every turn.
- **A large drop only counts when memory is also genuinely scarce**, and a
  re-plan *continues* the turn. Only the abort rung aborts.

ARIA will not swap the model to disk to keep going.

## 7. Device selection and placement

The most consequential startup decision is where the model runs. Three rules.

**Ask the backend, not the OS.** Selection uses the accelerator survey (§3), not
`lspci`. Only devices ggml registered are candidates.

**Pin by visibility, not by index.** llama.cpp filters its own device list — it
hides integrated GPUs when a discrete one is present — so `main_gpu=1` can be
rejected as out of range on a machine that plainly has two GPUs. ARIA instead
sets `GGML_VK_VISIBLE_DEVICES` (or the CUDA/HIP equivalent) so exactly one
device is visible and index 0 is unambiguous. This must happen **before**
`llama_cpp` is imported anywhere in the process.

**Fit is arithmetic against installed capacity.** Device, layer count, context
length and encoder placement are resolved together by one function
(`inference.devices.plan_placement`), against *installed* VRAM minus a reserve of
20% or 768 MiB, whichever is larger.

Sizing against *free* VRAM is unsafe: a plan that fits with a bare desktop
overflows the moment a browser opens, and Vulkan does not refuse when it runs
out — it spills to host memory, where decode collapses roughly tenfold while
prefill stays fast, which makes the symptom hard to read. Three consequences:

- installed capacity minus the reserve is the planning budget;
- the KV cache is sized from that budget, not from system RAM, whenever
  generation is on a discrete GPU;
- the encoders share the card only if what remains still holds the model and a
  usable context. Generation is what the user waits on, so it wins.

**Preference order is discrete GPU → integrated GPU → CPU**, sorted by kind
first and capacity second. Sorting by capacity alone inverts this on a real
laptop: an integrated GPU reports 7.7 GiB of shared system RAM against a
discrete card's 4.0 GiB, and the discrete card is several times faster.

## 8. Inference

### Layers

```
InferenceEngine   wires a SessionPlan to the Gateway
      │
InferenceGateway  prefill / generate_stream / cancel, prefix-KV cache,
      │           stop-token handling, context-overflow guard
      │
Backend           tokenize, eval, sample, accept, save_state, load_state
      └── GGUFBackend (llama.cpp)
```

The backend contract is deliberately low-level. Caching, streaming and boundary
detection live in the Gateway, so any future backend gets them for free.

### Model registry

`inference/registry.py` resolves a tier to a file and **verifies it against a
pinned SHA-256 hash** before loading. A file with the right name and wrong
contents raises rather than loading. Hashes live in `inference/manifest.py`.

### Prefix-KV cache

The prompt splits into a **stable prefix** (system instructions, tool schemas,
retrieved context) and a **volatile suffix** (the conversation turn). Caching
the prefix's KV state avoids re-running the transformer over it each step.

**It is enabled only for CPU inference.** On a GPU the trade inverts: restoring
a cached 1139-token prefix costs ~523 ms against ~486 ms to simply recompute it,
because restoration copies the state across the host/device boundary while GPU
prefill runs at over 1200 tok/s. Worse, `llama.cpp`'s state save allocates a
buffer for the *whole* context window — 302 MiB at 8192 tokens — plus two
copies, on every miss. Left on, ten chat turns grow resident memory from 1.1 GiB
to 6.2 GiB. `InferenceEngine._prefix_cache_budget()` returns 0 for any non-CPU
device, which disables the cache without removing it.

### Speculative decoding

A small draft model proposes `k` tokens; the target verifies them in one forward
pass. It only ever accepts a drafted token that matches the target's own greedy
choice, so the emitted sequence is exactly what the target would have produced
alone — speculation changes speed, never output. It requires a shared tokenizer
(checked against metadata) and stays off until self-tuning measures a net gain,
because verification requires `logits_all=True`, which makes every target pass
more expensive.

### Measurement and re-calibration

After loading, setup measures real decode and prefill, taking the **best of
several runs** — interference is one-sided, so the fastest round is closest to
the truth.

That one measurement then **propagates**: decode is bandwidth-bound, so one real
number fixes the device's effective bandwidth, and `inference/recalibrate.py`
re-derives every other tier by weight size and recomputes the capability class.

Verification checks **both halves of latency**: decode rate against the class
target, and time-to-first-token, since a model that decodes acceptably but takes
fifty seconds to begin answering is unusable. Failing either, setup steps down a
tier and measures again. This can only ever step *down*.

## 9. Retrieval

### Ingestion

`os.walk` with directory pruning *before* descending — a `node_modules` costs
one comparison rather than forty thousand. Skip rules operate on three levels:
bare directory names, path fragments, and names that are ambiguous
(`extensions`, `Default`, `Storage`) which are pruned only *below a hidden
directory*, so a user's own `extensions/` folder survives.

The governing rule: **configuration is a document, application state is not.**
Generated files are recognised by shape (minified bundles, content-hashed
assets), and any single file contributes at most 80 chunks.

### Chunking

- **Code** → function and class units. Python uses `ast` for exact boundaries;
  other languages fall back to a line window, so no language is unsupported.
- **Prose** → overlapping sentence windows, tracking the Markdown heading path
  as the chunk's `section`.

Sizes are expressed in pinned `chunk_prose_tokens`, approximated by whitespace
words scaled at ~0.75 words/token — a dependency-free proxy applied identically
at index and query time.

### Indices

- **Dense**: a single float32 matrix, memory-mapped, cosine similarity via inner
  product on normalized vectors. Exact search, which is correct and fast at
  personal scale.
- **Sparse**: hand-rolled Okapi BM25 over a code-aware tokenizer that keeps
  `get_user_id`, `std::vector` and `kebab-case` whole *while also* emitting
  their sub-parts, so either the whole identifier or a part matches.

Both use tombstones for deletion, with compaction rewriting without the dead
rows.

### Query path

```
classify → [HyDE] → dense ∥ sparse → RRF fusion → [cross-encoder rerank] → top k
```

Queries are classified by cheap heuristics into *lexical* (exact symbol → BM25),
*factoid* (semantic → dense + rerank) or *complex* (→ hybrid + rerank).

**RRF** merges dense and sparse by *rank*, not score, which is why cosine
similarities never have to be calibrated against BM25 scores:
`score(d) = Σ 1/(k + rank(d))`.

The **cross-encoder** reads query and chunk together rather than embedding them
independently, via llama.cpp's rank pooling (`pooling_type=4`) — the same
runtime as everything else, no second framework.

**HyDE** drafts a hypothetical answer whose embedding bridges vocabulary gaps.
**Multi-hop** splits a multi-part question, retrieves per sub-question and merges
by RRF. Both cost an extra inference pass and stay off until measured to help.

### The compatibility guard

Before any query, the index's stamped schema version and embedding-model identity
are checked against the current provisioning plan. On mismatch, retrieval is
**blocked** until rebuild. A vector from embedding model A is meaningless against
an index built with model B, and the similarity numbers would be silently wrong;
the guard converts silent corruption into a loud failure.

## 10. Index freshness

The index is a snapshot; the machine keeps moving. Two mechanisms, both built on
a `filestat.json` sidecar mapping each indexed path to `mtime_ns:size`.

**At startup** the walk stats every candidate file and opens only those whose
stat differs. Confirming 5,519 files as current takes ~0.3 s and does not load
the embedding model. When nothing changed, the index is not rewritten at all —
rewriting 17,530 chunk records and a 27 MB matrix to produce byte-identical
files is pure cost, and it is the common case.

The sidecar records every file *examined*, not every file indexed. Files that are
readable but yield no chunks must still be recorded, or they are re-extracted on
every pass and the fast path never fires.

**Per query**, the handful of chunks about to reach the model are stat-checked.
A chunk whose file changed is marked stale and its text is **re-read from disk**
rather than dropped or quoted — the path is still the right pointer, and asking
a small model to "go read the file" does not reliably work. A deleted file
degrades to an explicit note.

Content hashing remains the authority during ingestion (a touched file need not
be re-embedded); `stat` is the right instrument for "might this have changed?"
because it never misses a real edit and a false positive costs one re-read.

## 11. The orchestration loop

A bounded reason–act loop: the model reasons, optionally calls a tool, observes
the result, repeats — until it emits a final answer or hits the step limit.

Tool calls use the Hermes/Qwen convention the model was trained on:
`<tool_call>{"name": …, "arguments": {…}}</tool_call>`. Generation **stops at
`</tool_call>`** so the model cannot hallucinate the observation; the real tool
runs and its result is injected as the next turn.

### Prompt structure

```
STABLE PREFIX    system instructions · host facts · tool schemas
                 · retrieved context · live system state
VOLATILE SUFFIX  conversation history · this question · tool exchanges
```

### Compensating for a small model

The model that fits on a laptop GPU is 3B–7B, and it fails in specific, repeated
ways that prompting alone does not fix. The loop compensates structurally.

**It gathers before it asks.** File questions are auto-grounded with retrieval;
machine questions are auto-grounded with live state — the orchestrator maps the
question to a `system_report` topic, runs it, and puts the output in the prompt.
Asked "how much disk is free", a small model reliably answers *"we can use the
`df` command to find out"* — a description of the work instead of the work. With
the output already present, the worst case is a well-grounded answer.

**Retrieval is gated.** It is skipped for questions about ARIA itself, about the
conversation, or with no subject an index could match. A query built entirely
from common words returns whatever sits nearest in embedding space, which the
model then answers from. Discarding low-scoring results instead does not work:
measured against a real index, contentless queries scored up to 0.44 while
genuine questions scored as low as −1.04, so no threshold separates them.

**Reports lead with the answer.** Raw output is ambiguous in ways it is not to a
person — asked about free memory, the model reads the *free* column of `free -h`
(unused pages) rather than *available*. The relevant number is computed and
stated first.

**Three corrections, each at most once per turn**, fired when no tool ran and the
answer shows it: claiming an action never performed; refusing a file never
opened; describing a command instead of running it.

**Both tool-call formats are accepted.** Under a long prompt the model reverts
from `<tool_call>` to a fenced ```json block. Rejecting that produces the worst
available outcome: the model believes it called the tool, nothing runs, and the
user receives a description of an action instead of its result.

**A turn always answers.** Out of steps, the loop spends one final pass that must
conclude from what the tools returned.

### Fitting the context window

The prompt is assembled from independently sized parts while the window is chosen
from memory. When they disagree, llama.cpp does not truncate politely — it fails
the batch, the decode errors, and continuing to use the context can abort the
process. Three defences in depth:

- **A floor on the window.** 4096 tokens is the smallest ARIA plans, regardless
  of how slow prefill looks. A model too slow for that should be a smaller model.
- **The loop fits the prompt before sending**, shedding in order of least value:
  oldest tool exchanges → retrieved excerpts → live state → older conversation.
  What was cut is reported as a `trimmed` event.
- **The gateway refuses an oversized prompt** rather than passing it down, and a
  mid-stream decode failure resets the context and ends the turn cleanly.

## 12. The safety boundary

ARIA runs unconfined — an assistant that cannot read `/etc`, check `journalctl`
or install a package is not an assistant for your machine. Because nothing else
stands between the model and the filesystem, `orchestration/safety.py` is
strict.

Three verdicts on every action before it runs:

| verdict | rule |
|---|---|
| **SAFE** | the command and its arguments match a recognized read-only diagnostic |
| **CONFIRM** | anything else — the default |
| **BLOCK** | matches an irreversible-damage pattern |

**The default is CONFIRM.** An unrecognised tool prompts rather than runs, so a
program nobody classified is never assumed safe.

**Privilege wrappers are stripped.** `sudo`, `pkexec` and `doas` are unwrapped
and the real command is classified on its own merits, so `sudo rm -rf /usr/lib`
is judged on the `rm`.

**Python is classified by AST.** Pure computation runs; anything importing
beyond a safe list or calling `open`/`exec` asks.

**Writes are scoped by destination**: inside the workspace is free, outside asks,
and protected prefixes (`/boot`, `/etc/passwd`, block devices) are blocked.
**Credential material** is refused to the read tools and excluded from the index.

### Approval transport

Approval is per action and never remembered. It is delivered through a **queue,
not a direct callback**: the tool needing approval is called from deep inside the
orchestrator's generator, which the front-end is itself blocked on, so a blocking
callback would deadlock the approval request behind the approval it requests.

The turn therefore runs on a worker thread publishing events to a queue; the
front-end answers via a separate `/api/approve` request from another thread. A
silent front-end times out into a refusal rather than pinning the thread forever.

### Execution

`orchestration/executor.py` runs approved actions directly, with a wall-clock
timeout, output caps and **process-group kill** so a runaway cannot hang the
assistant. Files overwritten or deleted through ARIA's own tools are copied to
`data/backups/<timestamp>/` first.

## 13. Session and interfaces

`AriaSession` boots the stack once — setup state → plans → device → model →
index refresh → retrieval → tools → orchestrator — then serves turns to whichever
front-end asked. Order matters: the index is refreshed *before* the retriever is
constructed, because the retriever loads chunks and vectors into memory at
construction.

Three front-ends share it: the single-file web UI, the terminal REPL, and the
HTTP API. The server binds **loopback only** and validates both a bearer token
generated per run and the `Host` header; a non-loopback bind raises rather than
starting.

The UI is one self-contained HTML file with no build step and no external
requests, served with the token injected at request time.

## 14. Self-tuning

`benchmark/` runs each optional feature against its alternative **on this host**
and records the delta with a decision. A feature must win by at least 5% to stay
on. Nothing is enabled because it sounds good.

Crucially, a feature that could not be measured falls back to the capability
default rather than being recorded as a loss it never had a chance to avoid.

## 15. Persistent state

```
data/
├── setup.json                     every decision, with reasons (schema-versioned)
├── models/                        GGUF files, hash-verified
├── index/machine/                 chunks.jsonl, dense vectors, BM25 postings,
│                                  fingerprints.json, filestat.json, stamp.json
├── calibration/<host>.json        measurements, keyed by hardware fingerprint
├── tuning/<host>.json             benchmark verdicts
├── plans/provisioning_plan.json   pinned index parameters
└── backups/<timestamp>/           copies of anything ARIA overwrote or deleted
```

`setup.json` carries a schema version; an incompatible one triggers re-setup
rather than being misread. The calibration cache is keyed by a **profile
fingerprint** — a hash over material hardware identity (CPU, cores, RAM, ISA,
GPU) that deliberately excludes transient facts like available RAM, so ordinary
load fluctuation does not invalidate it.

All paths resolve absolutely through `runtime/paths.py`, anchored at the project
root or `ARIA_HOME`. Nothing is relative to the working directory, since the
assistant is invoked from anywhere.

## 16. Failure handling

The system is built to degrade rather than fail:

| failure | response |
|---|---|
| no GPU visible to the backend | run on CPU; setup reports the mismatch and how to fix it |
| plan does not fit memory | walk the degradation ladder; stop and explain only if minimal mode still fails |
| memory pressure mid-session | trim → evict → re-plan → refuse the turn |
| prompt exceeds the window | trim in value order; refuse with a clear message if it still will not fit |
| decode fails mid-stream | reset the context, end the turn with what was produced |
| index schema mismatch | block retrieval, require a rebuild |
| model hash mismatch | refuse to load |
| cross-encoder unavailable | fall back to fusion order, note it in the result |
| all web providers blocked | say so rather than inventing an answer |
| setup interrupted | resume from artifacts already on disk |

The pattern throughout: **an optional component that fails degrades; a
correctness invariant that fails blocks.**

## 17. Testing strategy

`tests/` is hardware-agnostic by design — the suite passes on CI and on the
target laptop alike. Model-dependent tests skip when the GGUF is not provisioned
rather than failing.

The high-value groups:

- **Safety** — the regression suite for the boundary that replaces a sandbox.
  Destructive commands must be refused, mutating ones must require approval,
  read-only ones must run without nagging, and privilege wrappers must not hide
  the real command.
- **Plan contracts** — fractional memory math, the session plan never mutating
  the pinned provisioning plan, the degradation ladder's order, watchdog
  escalation.
- **Device preference** — discrete over integrated even when the integrated
  device reports more (shared) memory.
- **Retrieval** — the compatibility guard, incremental re-indexing, freshness
  detection, and that browser and editor state is never indexed.
- **Resource regressions** — resident memory must not grow across turns.

Fakes replace models where the contract is what matters: a deterministic hashing
embedder exercises the full ingest→dense→search path without a GGUF.
