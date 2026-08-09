# Architecture

ARIA is a local assistant for one machine. It is built around a single idea:
**measure the machine, then use all of it.** Every consequential decision —
which device runs the model, which model, how long a context, which optional
features — is made from a measurement taken on this hardware rather than from a
default someone picked for an average laptop.

This document describes what the system does now. `Ref_Matarials/ARIA_Architecture.md`
is the original design draft; where the two disagree, this one is current.

## Two phases

```
  Phase 1 — setup (once)                    Phase 2 — use (every day)
  ────────────────────────                  ─────────────────────────
  hardware profile                          web UI  ·  terminal  ·  HTTP API
  calibration under load                              │
  resource plan                                  AriaSession
  model download + measurement                        │
  knowledge index                             Orchestrator (ReAct loop)
  self-tuning                                    ├── retrieval
        │                                        ├── tools ── safety review
        └──────► data/setup.json ───────────►    └── inference
```

Phase 1 answers "what can this machine do?" and writes it down. Phase 2 reads
that file and starts in seconds. Nothing in Phase 2 re-derives a Phase 1
decision.

## Layers

| package | responsibility |
|---|---|
| `profiler/` | CPU, memory, disk, thermal, GPUs; and `accelerator.py`, which asks the inference backend which devices it registered |
| `calibration/` | sustained bandwidth and compute under load, thermal derating, capability class |
| `resource_manager/` | fractional memory budget, model tier, context length, device routing, feature resolution, degradation ladder |
| `inference/` | GGUF backend, model registry with hash verification, prefix-KV cache, streaming, speculative decoding, device selection |
| `retrieval/` | extraction, chunking, dense + sparse indices, RRF fusion, cross-encoder reranking, HyDE, multi-hop |
| `orchestration/` | the ReAct loop, the tool set, **the safety review**, the executor |
| `interface/` | session, loopback HTTP API, web UI, terminal REPL |
| `bootstrap/` | the setup flow and its menus |
| `runtime/` | console output policy, setup state, path resolution |
| `benchmark/` | self-tuning: measure each optional feature, keep the winners |

## Device selection

The most consequential thing ARIA does at startup is choose where the model
runs. Three rules:

**Ask the backend, not the operating system.** `profiler/accelerator.py` runs a
subprocess that imports llama.cpp and enumerates the devices ggml actually
registered, with each one's free memory. A GPU in `lspci` that no installed
backend can drive is not a device you can use.

**Pin by visibility, not by index.** llama.cpp filters its own device list — it
hides integrated GPUs when a discrete one is present — so `main_gpu=1` can be
rejected as out of range on a machine that plainly has two GPUs. ARIA instead
sets `GGML_VK_VISIBLE_DEVICES` (or the CUDA/HIP equivalent) so exactly one
device is visible and index 0 is unambiguous. This has to happen **before**
llama.cpp is imported: ggml fixes its device list when the shared library loads.

**Fit is arithmetic against installed capacity.** Device, context length and
encoder placement are resolved together by one function
(`inference.devices.plan_placement`) against installed VRAM minus a fixed
reserve for the desktop — not against free VRAM.

That last distinction was expensive to learn. Sizing from *free* VRAM and then
loading the embedder and cross-encoder onto the same card produced a session
that asked a 4 GiB GPU for 3.3 GiB with a bare desktop: fine at setup, over the
line the moment a browser opened. Vulkan does not refuse when it runs out — it
spills to host memory, where decode collapses from 61 tok/s to 9 while *prefill
stays fast* (which makes the symptom baffling) and system RAM disappears. Three
rules follow:

- installed capacity, minus 20% or 768 MiB, is what may be planned against;
- the KV cache is sized from that budget, not from system RAM, whenever
  generation is on a discrete GPU;
- the encoders only share the card if what remains still holds the model and a
  usable context. Generation is what the user waits on, so it wins.

Preference order is discrete GPU → integrated GPU → CPU, and it is the default
rather than something a benchmark has to earn. Setup then measures it, and the
self-tuning stage can demote it.

## Capability class

`C0`–`C3`, from two axes: RAM, and *compute units* (physical cores plus a credit
for a usable GPU — 8 for a card with ≥6 GiB of VRAM, 6 below that, 2 for an
integrated GPU). Calibration then caps the class by measured decode throughput.

The compute-unit credit exists because the original envelope counted only cores,
and a six-core laptop with a discrete GPU therefore classified as C0 — the floor
— which switched off every optional feature on a machine that decodes at
61 tok/s. Core count was standing in for "how fast can this generate tokens",
and on any machine with a GPU that proxy is wrong.

## Feature resolution

Features are not gated on the class letter. Each is resolved from the resource
it actually consumes (`resource_manager/features.py`):

| feature | the fact that decides it |
|---|---|
| cross-encoder reranking | the encoder budget fits the model, and one is pinned |
| speculative decoding | draft + target both fit the generation budget |
| HyDE, multi-hop | measured decode makes an extra 64-token pass cost < 2.5s |
| code execution | permitted; the safety layer, not a class letter, is the control |
| task adapters | an adapter is manifested for this model (none yet) |
| web access | permitted |

Every verdict carries its reason, which is what `aria status` prints. The
self-tuning stage can overrule any of them in either direction, but only where
it actually ran a benchmark — a feature that could not be measured falls back to
the capability default rather than being recorded as a loss it never had a
chance to avoid.

## Measurement: what it is and is not for

Measurement **verifies**; it does not size. Sizing comes from installed
hardware, which is constant. This split is what lets setup run on a machine the
user is still using, and it is why the same machine now picks the same model
every time.

Three properties make the measurements worth trusting:

**Best of N.** Interference is one-sided — another process, a GPU still ramping
its clocks, a driver compiling shaders can only make a run slower. The fastest
of several rounds is therefore closest to the truth. A single sample was not
merely noisy: one bad reading became the recorded decode rate, propagated to
every other tier, and chose the model.

**It propagates.** One measured tier fixes the device's effective bandwidth
(decode is bandwidth-bound: a token costs one pass over the weights), so
`inference/recalibrate.py` re-derives every other tier by size and recomputes
the capability class. Without this a GPU machine judges every tier it has not
run by a CPU roofline.

**It can only step down.** If the measured model cannot meet the decode target,
setup drops a tier and measures again. For "best answers" that floor is much
lower, because the user was told the bigger model would be slower and chose it
anyway.

An unmeasured roofline is never allowed to veto anything. Both the tier chooser
and the context chooser ignore their throughput inputs until a real measurement
exists — that CPU-derived guess is wrong by an order of magnitude on a GPU
machine, and it was independently responsible for picking a 1.5B model over a 3B
one and for pinning the context window to its 2048-token floor.

## The safety boundary

ARIA used to run every side effect inside bubblewrap. That was removed: an
assistant that cannot read `/etc`, cannot check `journalctl` and cannot install a
package is not an assistant for your machine. The boundary is now
`orchestration/safety.py`, and because nothing else stands between the model and
the filesystem, it is strict.

Three verdicts — **safe**, **confirm**, **block** — applied to every action
before it runs. The default is *confirm*: a command is classified safe only if
every program in it appears on the read-only allowlist, so an unrecognised tool
prompts rather than runs. Privilege wrappers (`sudo`, `pkexec`, `doas`) are
stripped and the real command is classified on its own merits. Python is
classified by AST: pure computation runs, anything importing beyond a safe list
or calling `open`/`exec` asks.

Approval is requested per action and never remembered. It is delivered through a
queue rather than a direct callback, because the tool that needs it is called
from inside the orchestrator's generator, which the front-end is itself blocked
on — a blocking callback there would deadlock the request for approval behind
the approval it is requesting. The turn therefore runs on a worker thread and
publishes events; the front-end answers from another thread.

Reads are broad but not unlimited: credential material (`~/.ssh`, `~/.gnupg`,
`*.pem`, `.env`, `/etc/shadow`) is refused to the read tools and excluded from
the index.

## Memory model

Every memory value derives from a fraction of a detected total; no absolute
constant appears in core logic.

```
reserve   = max(4 GB, 25% of RAM)          left for the OS and your apps
B         = available − reserve            the assistant's budget
  generation      60% of B                 model weights and runtime buffers
  KV cache        22% of B                 the context working set
  encoder         10% of B                 embedder and reranker
  retrieval cache  3% of B                 hot vectors and postings
  orchestrator     5% of B
```

Session plans float with real availability. When one does not fit, a fixed
degradation ladder runs — reduce context, drop query expansion, drop reranking,
drop speculation, drop a model tier, and finally minimal mode — and if even that
does not fit, ARIA stops and says what it needs rather than swapping to disk.

At runtime a watchdog samples memory before each turn and escalates the same way:
trim the conversation, evict the prefix-KV cache, re-plan, or refuse the turn.
Two things about it are deliberate, both learned from it misfiring:

- its baseline is taken **after** the stack is loaded. Measured against the
  planning snapshot it saw ARIA's own model and index as a three-gigabyte
  catastrophe and refused every turn a few messages into a conversation;
- a large *drop* only counts when memory is also genuinely scarce, and a
  re-plan **continues the turn** rather than aborting it. Only the abort rung
  aborts.

One exception: **model choice** is planned against total memory, not free
memory. Which model to download is a fact about the machine and has to be stable
between runs.

## Retrieval

Ingestion walks with `os.walk` and prunes directories before descending, which
is what makes a home directory tractable — a `node_modules` costs one comparison
rather than forty thousand. Code is chunked on function and class boundaries,
prose by overlapping sentence windows, and file fingerprints make re-indexing
incremental.

Scope is aggressive about what it excludes, and the reason is empirical: a naive
walk of a home directory found 18 000 indexable files and a quarter of a million
chunks, of which the great majority were editor-extension bundles, minified web
assets and browser state (one "log file" was a LevelDB store from a browsing
session). Pruning application state, recognising generated files by shape, and
capping any single file at 80 chunks brings that to 5 500 files and 18 000
chunks — five minutes instead of an hour, and a *better* index, since none of
the discarded material could have answered a question. The rule underneath:
**configuration is a document, application state is not.** Names that are
ambiguous (`extensions`, `Default`, `Storage`) are pruned only below a hidden
directory, so a user's own `extensions/` folder survives.

A query runs dense (bi-encoder over normalized vectors) and sparse (BM25) search
in parallel, fuses the two by reciprocal rank, and — when the budget allows —
rescores the shortlist with a cross-encoder that reads query and chunk together.
HyDE and multi-hop decomposition sit in front of that when measured decode makes
their extra pass affordable.

Indices are stamped with the provisioning plan that built them. A query is only
ever answered against an index built by the same embedding model and chunking
parameters currently in force.

## Working with a small model

The model that fits on a laptop GPU is 3B–7B, and it fails in specific, repeated
ways. Prompting alone does not fix them, so the loop compensates structurally:

**It gathers before it asks.** Just as a file question is auto-grounded with
retrieval, a machine question is auto-grounded with live state: the Orchestrator
maps the question to a `system_report` topic, runs it, and puts the output in
the prompt. Asked "how much disk is free", a small model reliably answers "we
can use the `df` command to find out" — a description of the work instead of the
work. With the output already there, the worst case is a well-grounded answer.

**Reports lead with the answer.** Raw output is ambiguous in ways it is not to a
person: asked about free memory, the model reads the *free* column of `free -h`
(unused pages) rather than *available* (what a program can actually get) and
reports a machine in crisis. Those numbers are computed and stated first.

**Three corrections, each fired at most once per turn**, when no tool ran and
the answer shows it: claiming an action it never performed; refusing a file it
never tried to read; describing a command instead of running it. Each pushes one
instruction back and lets the loop continue.

**Both tool-call formats are accepted.** The trained convention is
`<tool_call>…</tool_call>`, but under a long prompt the model reverts to a fenced
```json block. Rejecting that gave the worst outcome available: the model
believed it had made the call, nothing ran, and the user got a description of an
action instead of its result.

**A turn always answers.** Out of steps, the loop spends one final pass that
must conclude from what the tools returned. Returning nothing is the single
outcome a user can do nothing with.

## The prompt must fit the window

The prompt is assembled from independently sized parts — tool schemas for a
dozen tools, host facts, retrieved excerpts, live system state, conversation
history, tool observations — while the context window is chosen by the Resource
Manager from memory. Nothing used to reconcile the two, and when they disagreed
llama.cpp did not truncate politely: it failed the batch ("failed to find a
memory slot for batch of size 152"), the decode returned an error, and the next
call took the process down with a segfault.

Three defences now, in depth:

- **A floor on the window.** 4096 tokens is the smallest ARIA can work in, and
  the planner will not go below it however slow prefill looks. A model too slow
  for that window should be swapped for a smaller one, which is what setup's
  step-down does.
- **The loop fits the prompt before sending it**, shedding in order of least
  value: oldest tool exchanges, retrieved excerpts, live state, older
  conversation, and finally the tail of the instructions. What was cut is
  reported as a `trimmed` event.
- **The gateway refuses an oversized prompt** rather than passing it down, and a
  mid-stream decode failure resets the context and ends the turn cleanly instead
  of leaving it in a state where the next call aborts the process.

## Output policy

One place decides what the user sees (`runtime/console.py`). Progress is a line
that updates in place, not a log; detail is opt-in behind `-v`; errors always
print with the next action to take. llama.cpp's own backend banner is silenced by
redirecting file descriptor 2 around library initialization — the only thing that
works, since it is written before any Python logging callback can exist.
