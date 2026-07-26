# ARIA Phase 3 — Resource Manager: Usage & Expected Behaviour

Operator guide for **Phase 3**: the **Resource Manager**. It turns the Capability
Profile (Phase 1) and Calibration Record (Phase 2) into two concrete **plans**
that tell the rest of ARIA exactly how much memory to use, which model tier to
run, how long a context fits, how many threads to use, and where each component
executes.

> **What Phase 3 does.** Pure planning math — no models, no probes that stress the
> machine, no network. It reads the profile + calibration, resolves the fractional
> memory budget, picks a generation tier and context length, applies graceful
> degradation if things don't fit, and emits a **Session Plan** (floating) and a
> **Provisioning Plan** (pinned). It writes only a small local plan file.

> **Honest limitation.** No model file exists until Phase 4, so the plan selects a
> *tier* and resolves budgets but leaves the concrete model path as a Model-
> Registry placeholder. KV-cache footprint uses **representative** model
> architecture (labelled) until Phase 4 supplies real metadata. Decode/TTFT come
> from Phase 2's roofline estimates; the plan is honest about which SLOs that does
> and doesn't meet.

---

## 1. Run it

```bash
conda activate aria

# The Session Plan (floating: budgets, tier, context, routing, features)
python cli.py plan

# The Provisioning Plan (pinned: embedding model, chunking, tokenizer, schema)
python cli.py plan --provisioning

# See graceful degradation kick in by pretending less RAM is free
python cli.py plan --available-gib 1.5

# Machine-readable (the contract Phase 4 consumes)
python cli.py plan --json -o session_plan.json
```

By default `plan` reuses your cached calibration (fast). Add `--full-calibration`
to run the sustained-load probe first.

### Flags

| Flag | Effect |
|---|---|
| `--provisioning` | Show the pinned Provisioning Plan instead of the Session Plan. |
| `--available-gib N` | Override current free RAM (GiB) — great for watching degradation. |
| `--reprovision` | Force a new pinned Provisioning Plan (rebuilds indices in Phase 5). |
| `--full-calibration` | Run the sustained-load probe before planning. |
| `--json` / `-o FILE` / `--indent N` | JSON output / write to file / indent. |

---

## 2. Expected behaviour on your machine

On your **Ryzen 7 7445HS, ~14.4 GiB RAM** (finalized class **C0**), a Session Plan
looks like:

```
 ARIA — Session Plan (Phase 3, floating)
  Capability class           C0
  Degraded                   yes        (TTFT SLO only — see below)

MEMORY BUDGET (fractions of B resolved to absolutes, §14)
  RAM total / available      14.39 GiB / ~7.6 GiB
  Reserve (OS + apps)        3.73 GiB   (= max(4 GB floor, 25% of RAM))
  Assistant budget B         ~7.6 GiB   (= min(available, total − reserve))
    generation (0.60)        ~4.6 GiB
    kv cache (0.22)          ~1.7 GiB
    encoder (0.10)           ~0.8 GiB
    retrieval cache (0.03)   ~0.2 GiB
    orchestrator (0.05)      ~0.4 GiB

GENERATION
  Tier                       M  (~3.5B, 2.4 GiB quantized)   Fits: yes
  Est. decode                ~5.6 tok/s  (SLO met: yes)      ← meets C0's ≥4 tok/s

CONTEXT
  Context length             2048 tokens
  KV footprint / budget      ~0.07 GiB / ~1.5 GiB
  Est. prefill / TTFT        ~20 tok/s / ~103 s (budget 6 s, met: no)

ROUTING & THREADS
  Threads                    4          (= round(6 cores × 0.75), leave 1 free)
  Prefill / decode           CPU / CPU
  iGPU offload layers        0

FEATURE GATES (by class)
  reranking off · speculative off · adapters off · HyDE/multi-hop off · code-exec off
```

### How to read it

- **The fractional budget is the whole point (§14).** Nothing is a hard-coded
  byte count. `reserve = max(4 GB, 25% of RAM)`, `B = min(free RAM, RAM − reserve)`,
  then B is split 0.60/0.22/0.10/0.03/0.05. On a 32 GB machine every number here
  roughly doubles from the *same code and config* — that's the design goal.

- **Tier M, decode SLO met.** The largest tier whose weights (×1.25 safety) fit
  the 0.60·B generation budget *and* whose estimated decode clears C0's 4 tok/s
  floor. On your host that's **M** (~3.5B).

- **`Degraded: yes` — but only on TTFT.** Decode and memory are fine. The one
  unmet target is **time-to-first-token**, because Phase 2's *CPU-only prefill
  estimate* is pessimistic (it flags ~103 s to prefill 2048 tokens). The plan
  therefore picks the **smallest** context (2048) to minimize that, and says so.
  This is honest bookkeeping on an estimate — Phase 4 measures real prefill (and
  adds iGPU offload), which will change this substantially. It does **not** mean
  the machine is unusable.

- **Everything routes to CPU, 0 iGPU offload.** Correct for now: no backend can
  drive the iGPU yet (Phase 4/8). The plan notes decode prefers CPU (bandwidth-
  bound) and prefill would prefer the iGPU once usable.

- **Feature gates off at C0.** Reranking/speculative/adapters/HyDE etc. are gated
  to higher classes; at C0 the base model does everything via prompt steering.

### Watch graceful degradation (§16)

```bash
python cli.py plan --available-gib 1.5     # drops to tier XS (only tier that fits 0.9 GiB gen budget)
python cli.py plan --available-gib 0.4     # nothing fits → ARIA stops and reports, never swaps
```

The second prints a clean "cannot start" message with the unmet requirement —
the spec's "degrade, never crash, but never silently swap to disk" rule.

### The Provisioning Plan is pinned

```bash
python cli.py plan --provisioning
```

Its `Plan version` (e.g. `prov-3090fd687a26`) is stable across runs. A Session
Plan can never change these values; changing the embedding model or chunking
requires `--reprovision` (which, from Phase 5 on, rebuilds indices). This is what
guarantees an index is always read with the exact model that built it.

---

## 3. Self-test

```bash
conda activate aria
python -m pytest tests/ -q      # Phases 1 + 2 + 3, ~1 min (runs real probes)
```

---

## 4. What the plans are *for*

- **Phase 4 (Inference)** consumes the Session Plan: it loads the selected tier's
  real GGUF (resolving the placeholder), applies the thread count and routing, and
  re-calibrates decode/prefill with the real backend — replacing the estimates.
- **Phase 5 (Retrieval)** consumes the Provisioning Plan: it builds indices under
  the pinned embedding model/chunking/schema and enforces the compatibility guard.
- The **memory watchdog** and **accelerator scheduler** built here are wired into
  the live turn by the Orchestrator (Phase 6).
