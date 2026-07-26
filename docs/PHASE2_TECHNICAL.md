# ARIA Phase 2 — Calibration Subsystem: Technical Explanation

What was implemented in Phase 2 and why, at the level where you can read the code
and follow each decision. Section numbers (`§n`) refer to
`Ref_Matarials/ARIA_Architecture.md`.

Phase 2 is **Build Order step 2** (§32):

> *Calibration Subsystem → measured throughput/latency with a sustained-load
> probe; finalize Capability Class.*

Its contract (§11):

> *Calibration Record — a structure mapping each candidate configuration (model
> tier × compute target) to measured decode throughput, prefill throughput curve,
> encoder throughput, index-search latency, and sustained-vs-peak ratio. The
> Capability Class is finalized by combining the profile with this record.*
> *Invariants: immutable once produced; reflects sustained performance; the
> finalized class is a deterministic function of (profile, calibration).*

---

## 1. The central design tension, and how it's resolved

The spec wants Calibration to measure **decode/prefill throughput per model
tier**. But the build order puts Calibration at step 2 and the **inference
backend at step 4** — so at this point there is *no way to run a model*.

This is the same shape of problem Phase 1 faced ("hardware present, but no backend
to use it") and it's resolved the same honest way:

- **Measure** what bare hardware allows *today*: sustained memory bandwidth,
  compute throughput, and — the centerpiece — the **sustained-vs-peak thermal
  ratio**.
- **Estimate** per-tier decode/prefill from those measurements via a **roofline
  model**, and label every estimate `measured: false, method:
  "roofline-estimate"`.
- **Design a seam** so Phase 4 drops real measurements into the *same*
  `CalibrationRecord` with no contract change.

So Phase 2 delivers a genuinely useful, honest record now, and becomes exact
later. Nothing here pretends to a precision it doesn't have.

---

## 2. Code map

```
calibration/
├── models.py          # frozen CalibrationRecord + sub-structures (+ from_dict)
├── tiers.py           # §15 model-tier table (params, quantized size)
├── slo.py             # §6 per-class SLO targets + class-rank helpers
├── sensors.py         # read CPU temp / frequency during the load probe
├── bandwidth.py       # sustained MULTI-THREADED memory bandwidth  (measured)
├── compute.py         # peak CPU compute GFLOP/s via BLAS matmul    (measured)
├── sustained_load.py  # sustained-load thermal probe — the centerpiece (measured)
├── roofline.py        # decode/prefill/TTFT estimates per tier      (estimated)
├── classify.py        # finalize Capability Class from (profile, calibration)
├── cache.py           # fingerprint-keyed on-disk cache
├── calibrator.py      # orchestrator → CalibrationRecord
└── render.py          # human-readable view
```

Same discipline as the Profiler: probes are focused and independent; only
`calibrator.py` composes them and applies policy.

---

## 3. The measured probes

### 3.1 Sustained memory bandwidth (`bandwidth.py`)

Decode throughput on an integrated-memory host is capped by memory bandwidth
(§15), so this is the most decision-relevant measurement. Phase 1 shipped a
*quick, single-threaded* proxy; Phase 2 needs the real aggregate number, because
inference saturates the controller with many threads.

- Several worker threads each stream their own large buffer with `numpy.copyto`.
  numpy releases the GIL during the C-level copy, so the threads genuinely run in
  parallel and load multiple memory channels — exactly what real inference does.
- Thread count comes from the §15 policy (`thread_pct = 0.75` of physical cores).
- Reports aggregate sustained GiB/s (read+write counted). Falls back to a
  single-threaded `bytearray` memcpy if numpy is missing.

On your host: ~18–23 GiB/s across 4 threads. (Lower than Phase 1's ~22 GiB/s
single-stream proxy is expected — this figure is honest about multi-thread
contention rather than a best-case single copy.)

### 3.2 Peak compute (`compute.py`)

Prefill (prompt processing) is compute-bound, so TTFT depends on FLOP throughput
(§15). We measure it with a dense `N×N` matmul — the GEMM shape that dominates
transformer prefill — via numpy's BLAS backend, the same kind of optimized kernel
a real backend uses. FLOPs = `2·N³`; we time warm runs and report peak GFLOP/s.

On your host: ~320 GFLOP/s (float32, N=2048) — healthy for a 6-core Zen4 with
AVX-512.

### 3.3 Sustained-load probe (`sustained_load.py`) — the centerpiece

This is Phase 2's marquee feature, the analog of Phase 1's bandwidth probe. Peak
throughput on a thin laptop is a fiction: the first seconds run at boost clocks,
then the chip throttles. The spec demands *sustained* numbers "after thermal
steady state" (§6) and a *sustained-vs-peak ratio* in the record (§11).

Method:
- Run an all-core BLAS matmul in a tight loop for a configurable duration.
- Each iteration, record instantaneous GFLOP/s **plus** the hottest thermal-zone
  temperature (`/sys/class/thermal/*/temp`) and current CPU frequency (psutil).
- From the time series extract **peak** (best of the early/cold window),
  **sustained** (median of the final/steady window), the **ratio**, and whether
  **throttling** occurred (throughput fell while temperature rose or frequency
  dropped). A steady-state heuristic checks that the final window's variance is
  small; if not, it advises a longer `--duration`.
- The stored sample series is downsampled to ≤40 points to keep the record small.

On your host (8s probe): **362 → 296 GFLOP/s, ratio 0.82, throttling: yes**, temp
59 → 68 °C. The chip lost ~18% within seconds — precisely the decay a peak-only
number would have hidden. A 60s run settles the sustained figure and flips
`reached_steady_state` to true.

Because it pegs every core, the probe is opt-out (`--no-sustained`) and the CLI
announces it before starting.

---

## 4. The estimates (roofline, `roofline.py`)

The estimator turns measured host limits into per-tier throughput using the same
physics the spec's routing rests on:

- **Decode is memory-bound.** Each decoded token streams the whole quantized
  weight set once, so
  `decode_tok/s ≈ decode_eff · sustained_bandwidth_bytes/s / weight_bytes`.
  This is well-founded; `decode_eff = 0.70` accounts for real-kernel overhead vs
  a raw memcpy. It's the column to trust most.

- **Prefill is compute-bound.** One prompt token ≈ `2·params` FLOPs, so
  `prefill_tok/s ≈ prefill_eff · peak_FLOP/s / (2·params)` and
  `TTFT ≈ ctx / prefill_tok/s` at a representative `ctx = 2048`. This is a
  **CPU-only worst case**: a real quantized int8/int4 kernel (AVX-512 VNNI) and
  iGPU offload beat a float32 GEMM, so `prefill_eff = 0.50` is a deliberately
  rough placeholder. Phase 4 replaces it with measurement.

Every `TierEstimate` carries `measured = False` and `method =
"roofline-estimate"`, and the whole record has `estimated = True`. The `fits`
column uses a simplified §14 budget (below) purely to decide which tiers are even
relevant on this host.

---

## 5. Finalizing the Capability Class (`classify.py`)

The class must be a **deterministic function of (profile, calibration)** (§11).
The rule:

```
finalized = min(
    profile envelope class,                       # Phase 1 hardware ceiling (cores/RAM)
    highest class whose decode SLO the best       # Phase 2 throughput ceiling
        fitting-tier estimate meets
)
```

then a **thermal step-down**: if the sustained-load probe saw throttling and the
thermally-derated best decode would fall below the finalized class's own decode
floor (§6), drop one class and record why. Calibration can **confirm or
downgrade**, never inflate beyond the hardware envelope.

Worked example on your host:
- Envelope class (Phase 1): **C0** (6 cores < the 8 C1 needs).
- Best fitting-tier estimated decode: ~32 tok/s → meets even the C3 decode floor.
- `min(C0, C3) = C0`, bound by the hardware envelope.
- No thermal step-down needed (derated decode still clears C0's 4 tok/s floor).
- Rationale explicitly notes the decode headroom and that cores/RAM are the limit.

The budget math used for "fits" and for tier selection mirrors §14/§15 as a
*stable echo* (reserve = `max(4 GiB, 0.25·RAM)`, `B = RAM − reserve`, generation
budget = `0.60·B`, `safety_factor = 1.25`). The authoritative budgeting is the
Resource Manager's job (Phase 3); this echo exists only so the class is
reproducible and explainable, and it uses **total** RAM (not transient available
RAM) so the class doesn't flicker between runs.

---

## 6. Caching (`cache.py`)

Per §10, the record is cached and "subsequent startups reuse the cache unless the
profile changes materially."

- The cache key is a **profile fingerprint**: a SHA-256 over the host's *material*
  hardware identity (CPU vendor/model, physical/logical cores, present ISA, RAM
  rounded to GiB, integrated-GPU identity). Transient facts (available RAM) are
  excluded, so ordinary load changes don't invalidate it; a CPU/RAM/GPU change
  does.
- Stored at `data/calibration/<fingerprint>.json` (gitignored, never synced),
  written atomically (temp file + `replace`). Loads are rejected on schema or
  fingerprint mismatch. Nothing here touches the network.
- `--refresh` forces re-measurement; `--no-cache` bypasses read and write.

`CalibrationRecord.from_dict()` reconstructs the frozen record from cached JSON,
so a cache hit returns the same typed object a fresh run would.

---

## 7. How this satisfies the Phase-2 acceptance bar

| Requirement (§11/§32) | Where it's met |
|---|---|
| Measured throughput/latency | `bandwidth.py`, `compute.py` (genuinely measured) |
| **Sustained-load probe** to thermal steady state | `sustained_load.py` — measured ratio 0.82 with throttle detection on your host |
| Sustained-vs-peak ratio in the record | `SustainedLoadResult.sustained_to_peak_ratio` |
| Capability Class finalized from (profile, calibration) | `classify.py`; verified by `test_classification_deterministic` |
| Deterministic class; never inflated beyond envelope | `test_calibration_never_upgrades_beyond_envelope` |
| Immutable record | frozen dataclasses + tuples; `test_record_is_frozen` |
| Cached; reused unless profile changes materially | `cache.py` fingerprint; verified by a cache round-trip |
| Never transmits anything | probes + cache are purely local; no sockets opened |

---

## 8. Deliberate limitations (and who fixes them)

- **Per-tier decode/prefill are estimates, not measurements.** Forced by the
  build order (no backend until Phase 4). Labelled everywhere; Phase 4
  re-calibration replaces them behind the same contract.
- **Only the CPU compute target is characterized.** The iGPU/NPU can't be
  calibrated without a backend that drives them (§10 accelerator rule) — Phase
  4/8. The record notes this rather than guessing.
- **Encoder throughput and index-search latency are `pending`.** They need the
  Knowledge & Retrieval subsystem (Phase 5). Recorded as explicit placeholders,
  not fabricated.
- **Prefill/TTFT efficiency is a rough placeholder.** Quantized kernels and iGPU
  offload change it materially; treated as a CPU-only worst case until measured.

Each limitation is discharged by a specific later phase that consumes this exact
record — the point of building bottom-up.
