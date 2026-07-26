# ARIA Phase 4 — Inference Subsystem: Technical Explanation

What Phase 4 implements and why. Section numbers (`§n`) refer to
`Ref_Matarials/ARIA_Architecture.md`.

Phase 4 is **Build Order step 4** (§32):

> *Inference Subsystem → mandatory GGUF backend end to end (CPU path first, then
> iGPU) through the stable Gateway, with Prefix-KV caching and the Model
> Registry's integrity verification; optional backends added behind the same
> interface only afterward.*

This is the phase where ARIA stops estimating and starts *running a model*. It is
also where the "self-optimizing, nothing hard-coded" principle becomes concrete:
the machine downloads and runs **the tier the Resource Manager selected for it**,
and then **re-calibration replaces the estimates with measurements**.

---

## 1. The tier is chosen, not coded

The user picked the model *family* (Qwen2.5-Instruct); the *tier* is decided per
machine. The manifest (`inference/manifest.py`) lists one model per tier
(XS→XL), all Q4_K_M GGUFs, and `provision`/`generate` ask the Resource Manager
which tier *this* host should run. On this laptop that resolves to **M (~3B)**; on
a weaker machine the identical code provisions XS; on a 64 GB desktop, XL. No
device-specific value is written anywhere — the selection is computed from the
profile + calibration every time.

---

## 2. Code map

```
inference/
├── manifest.py       # §20 tier→model menu, with SHA-256 pinned from HF metadata
├── registry.py       # §20 Model Registry: resumable download, verify, resolve, refuse
├── backend_base.py   # §19 Backend Contract (abstract)
├── gguf_backend.py   # §19 mandatory GGUF backend via llama.cpp (CPU)
├── prefix_kv.py      # §18 Prefix-KV cache (content-hash keyed, LRU, budget-bounded)
├── gateway.py        # §19 Inference Gateway — the one stable interface
├── engine.py         # wires a Session Plan (Phase 3) to the Gateway
├── recalibrate.py    # measures real decode/prefill → updates the Calibration Record
└── models.py         # ModelMetadata, GenerationChunk, GenerationStats, PrefixHandle
```

---

## 3. Model Registry & integrity (`registry.py`, §20)

The supply-chain invariant is enforced literally: **no model file is loaded that
has not passed hash verification, and downloads happen only during provisioning.**

- Each manifest entry carries a **SHA-256 pinned from Hugging Face's LFS metadata
  before any download** — so verification is against a known-good hash, not
  trust-on-first-use.
- `provision(tier)` downloads (the one permitted network step, forbidden in
  airgap mode), then hashes the file and **rejects + deletes** it on mismatch
  (`IntegrityError`). Only a verified file is kept.
- `resolve(tier)` re-hashes on every load, so a file tampered with *after*
  download is still caught before it reaches the backend.
- Downloads are **resumable**: a stalled transfer keeps its `.part` file and
  continues with an HTTP Range request, retrying with backoff. A 1.8 GB pull over
  a flaky link completes without restarting from zero. (Verified by
  `test_registry_rejects_bad_hash`, `test_registry_refuses_unprovisioned`,
  `test_registry_airgap_blocks_download`.)

---

## 4. Backend Contract & GGUF backend (`backend_base.py`, `gguf_backend.py`, §19)

The Gateway talks to *one* narrow contract (`load / metadata / tokenize / eval /
sample / accept / save_state / load_state`). The mandatory backend implements it
over llama-cpp-python (CPU build, `n_gpu_layers=0`). Two points matter:

- **Real metadata.** `metadata()` reads the GGUF header — `block_count`,
  `attention.head_count_kv`, `embedding_length`, `context_length` — and returns
  the *actual* layer/KV-head/head-dim/context-ceiling values. These replace the
  *representative* architecture Phase 3 had to assume, so KV-cache budgeting
  becomes exact.
- **Backend independence (§19 invariant).** Because everything above the contract
  is backend-agnostic, the OpenVINO/ONNX backends (and a Vulkan llama.cpp build)
  slot in later without touching the Gateway. The system is fully functional with
  this one backend alone.

CPU-only is deliberate for this phase. We removed the conda-forge llama.cpp build
(it enumerated and initialized the CUDA *and* Vulkan devices — including the
out-of-scope discrete GPU) in favour of a clean CPU wheel that reports
`supports_gpu_offload: False`. The iGPU/Vulkan build is a deliberate, measured
step later.

---

## 5. Inference Gateway (`gateway.py`, §19)

The single interface the rest of ARIA uses, identical across backends. It
implements the spec's operation list (`load_model`, `model_metadata`,
`tokenize`/`detokenize`, `prefill`, `generate_stream`, `apply_adapter`/
`clear_adapter` as no-ops, `cancel`). It holds the backend and the Prefix-KV
cache; **it decides no policy** — context length, threads, routing, and the KV
budget all come from the Session Plan.

---

## 6. Prefix-KV cache (`prefix_kv.py` + Gateway, §18)

The prompt is split into a **stable prefix** (system instructions, later: tool
schema + retrieved context) and a **volatile suffix** (the turn). Re-prefilling
that large prefix every step is the dominant latency on CPU, so:

- `prefill(prefix)` hashes the prefix text. On a **miss**, it evaluates the prefix
  once and snapshots the backend KV state (`save_state`). On a **hit**, it
  restores the snapshot (`load_state`, a memcpy) — the transformer never re-runs
  over the prefix.
- The cache is **LRU and bounded by the Session Plan's KV budget** (bytes), with
  eviction; the Memory Watchdog (§17) can call `evict_all()` under pressure.

`generate_stream` then processes only the volatile suffix and decodes. The
per-turn `GenerationStats` records `prefix_cache_hit`, so the win is visible.
(`test_prefix_cache_reused_across_turns` asserts a miss on turn 1, a hit on turn
2.)

---

## 7. Streaming & boundary signals (`gateway.py`, §18)

`generate_stream` yields `GenerationChunk`s: a `TOKEN` per decoded piece, then
exactly one terminal boundary — `FINAL_ANSWER` (EOS or a stop string),
`TOOL_CALL` (a configured marker appeared), or `CANCELLED` (`cancel()` was
called mid-stream). This is the mechanism the Orchestrator (Phase 6) uses to
dispatch a tool the moment the model calls one, without waiting for the full
completion. Phase 4 wires the mechanism; Phase 6 defines the tool-call protocol.

---

## 8. The self-optimizing loop (`recalibrate.py`, §10 "on demand", §33)

This is the payoff the user asked for — the system tunes to the machine, with no
hard-coded numbers:

1. Phase 2 *estimated* decode/prefill from a roofline (no backend existed).
2. Phase 4 loads the real model and `recalibrate` runs a short warmup + timed
   generation, measuring true decode and prefill tok/s **on this host**.
3. That measurement **replaces** the selected tier's estimate in the Calibration
   Record (`measured=True, method="measured-llama.cpp-cpu"`) and is re-cached.
4. The next `plan` resolves tier/context from the **measured** number.

So the loop Profile → Calibrate → Plan → Run → Re-calibrate → Plan closes, and
every downstream decision floats on measured reality.

---

## 9. How this satisfies the Phase-4 acceptance bar

| Requirement (§18–§20, §33) | Where it's met |
|---|---|
| Mandatory GGUF backend end-to-end, CPU first | `gguf_backend.py` + `gateway.py`; real generation via `generate` |
| One stable Gateway interface over the backend | `gateway.py` (§19 operation list) |
| Prefix-KV caching across steps/turns | `prefix_kv.py` + `Gateway.prefill`; reuse test |
| Integrity verification before load; no unverified artifact (§33.5) | `registry.py`; `test_registry_rejects_bad_hash` |
| Downloads only during provisioning; airgap forbids them | `registry.provision`; `test_registry_airgap_blocks_download` |
| Real metadata replaces estimates | `gguf_backend.metadata()` → exact KV math |
| Self-adapting after measurement | `recalibrate.py` closes the loop |
| No network at request time | `generate` loads a local verified file; only `provision` uses the network |

---

## 10. Deliberate limitations (and who fixes them)

- **CPU-only, iGPU offload = 0.** Matches the spec's "CPU path first." The Vulkan
  build + layer-offload tuning is the next step within the inference track.
- **Prompt assembly is minimal.** A ChatML system/user split lives in
  `engine.py`; the real prompt construction (tool schema, retrieved context, task
  steering, the full stable/volatile split) is the Orchestrator's job (Phase 6).
- **Tool-call boundary is a marker hook.** The mechanism streams a `TOOL_CALL`
  boundary; the actual tool protocol and sandbox arrive in Phase 6.
- **Speculative decoding / adapters (§21) are not built.** Gated extensions,
  deferred to Phase 8; the Gateway already exposes no-op adapter hooks.
- **Only the loaded tier is re-measured.** Other tiers keep roofline estimates
  until run — correct, since we only measure what we actually execute.
