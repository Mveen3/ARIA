# ARIA Phase 2 — Calibration Subsystem: Usage & Expected Behaviour

This is the operator guide for **Phase 2**: the **Calibration Subsystem**. Where
Phase 1 detected *what* your machine is, Phase 2 measures *how fast it actually
is* — and, importantly, how fast it **stays** once it heats up — then uses that
to **finalize** the Capability Class that Phase 1 left provisional.

> **What Phase 2 does.** It runs three quick-to-moderate measurements on your CPU
> and RAM (memory bandwidth, compute throughput, and a sustained-load thermal
> probe), estimates per-model-tier decode/prefill speed from those numbers, and
> writes a cached **Calibration Record**. No models are downloaded, no network is
> touched. The heaviest part (the sustained-load probe) deliberately pegs all
> cores to make the chip throttle so it can measure the drop.

> **Honest limitation (important).** ARIA's inference backend doesn't exist until
> **Phase 4**, so Phase 2 cannot run a real model. The per-tier decode/prefill
> numbers are **roofline estimates** derived from the measured host limits, and
> are labelled `measured: false` everywhere. Phase 4 re-calibration replaces them
> with real measurements. What *is* genuinely measured now: memory bandwidth,
> compute GFLOP/s, and the sustained-vs-peak thermal ratio.

---

## 1. Requirements

Same environment as Phase 1 — the `aria` conda env already has everything
(`numpy`, `psutil`). No new dependencies.

```bash
conda activate aria
```

---

## 2. Run it

```bash
# Full calibration (runs the ~30s sustained-load probe — pegs all cores, fans spin up)
python cli.py calibrate

# Faster: skip the CPU-pegging sustained probe (bandwidth + compute only)
python cli.py calibrate --no-sustained

# Longer sustained probe for a firmer steady-state reading (recommended once)
python cli.py calibrate --duration 60

# Machine-readable record (the contract Phase 3 consumes)
python cli.py calibrate --json -o calibration.json
```

### Flags

| Flag | Effect |
|---|---|
| `--duration SECONDS` | Sustained-load probe length (default `30`; try `60`). |
| `--no-sustained` | Skip the all-core sustained-load probe (no CPU pegging). |
| `--refresh` | Force a fresh calibration, ignoring/overwriting the cache. |
| `--no-cache` | Don't read or write the on-disk cache. |
| `--json` / `-o FILE` / `--indent N` | JSON output / write to file / indent width. |

The **first** full run measures and caches; **subsequent** runs are instant and
say `Source: cache` until the cache is refreshed or the hardware changes.

---

## 3. What it does to your system

- **Memory-bandwidth probe** (~1s): spins up several threads copying large numpy
  buffers to measure sustained multi-channel bandwidth.
- **Compute probe** (~1s): runs a few large float32 matrix multiplies (BLAS) to
  measure peak GFLOP/s.
- **Sustained-load probe** (default ~30s, opt-out): runs all-core matmuls in a
  tight loop, sampling throughput + CPU temperature + frequency over time to find
  the sustained-vs-peak ratio. **This heats the CPU and spins the fans on
  purpose** — that's how it measures throttling. It stops on its own.
- **Writes one small cache file** under `data/calibration/<fingerprint>.json`
  (gitignored). **No network, ever.**

---

## 4. Expected behaviour on your machine

Your **AMD Ryzen 7 7445HS (6 cores / 12 threads), ~14.4 GiB RAM** produces a
record close to this (exact numbers vary with thermal state and background load):

```
 ARIA — Host Calibration Record (Phase 2: Calibration Subsystem)
  Finalized class              C0   (provisional was C0)
    rationale  Envelope class C0 (cores/RAM); best fitting-tier estimated decode
               ~32 tok/s meets C3 decode SLO. Finalized C0, bound by hardware
               envelope (cores/RAM). Decode headroom would allow C3; the CPU
               core/RAM envelope is the limit.

MEASURED HOST LIMITS
  Memory bandwidth             ~18–23 GiB/s sustained (4 threads, numpy-mt-copy)
  Compute (peak)               ~320 GFLOP/s [float32, numpy-blas-gemm-2048]

SUSTAINED-LOAD PROBE (thermal steady state)
  Peak → sustained             ~360 GFLOP/s → ~300 GFLOP/s
  Sustained/peak ratio         ~0.82
  Throttling observed          yes
  Temperature                  ~59°C → max ~68°C

PER-TIER THROUGHPUT (roofline ESTIMATES — not measured)
  tier   params   quant  fits     decode   prefill   TTFT@2k  meets
  XS       0.5B    0.4G   yes   ~32 t/s   ...        ...        C3
  S        1.5B    1.1G   yes   ~12 t/s   ...        ...        C1
  M        3.5B    2.4G   yes   ~5 t/s    ...        ...        C0
  L        7.5B    4.7G   yes   ~3 t/s    ...        ...        —
  XL      13.5B    8.5G    no   ~1.5 t/s  ...        ...        —
```

### How to read it — the deliberate parts

- **Finalized class `C0`, "bound by hardware envelope (cores/RAM)".** This is the
  headline Phase 2 output. Your *decode* headroom is large (a small tier could
  hit 30+ tok/s, which on paper meets even C3's decode floor), but the Capability
  Class is capped by the hardware envelope from Phase 1 — **6 physical cores <
  the 8 that C1 wants**. So calibration **confirms C0** and tells you *why* you're
  not higher. Calibration can confirm or downgrade the class; it never inflates it
  beyond what the hardware allows.

- **The sustained-load probe caught real throttling.** On this laptop, throughput
  fell ~18% (ratio ~0.82) within seconds as the CPU went 59°C → 68°C. That is the
  entire point of the probe: a cold-start "peak" number would have overstated
  what you'll actually get during a long generation. If you run `--duration 60`
  the ratio settles to a firmer steady-state value (and `Reached steady state`
  flips to `yes`).

- **Per-tier numbers say `roofline ESTIMATES`.** Decode is a memory-bandwidth
  roofline (well-founded); prefill/TTFT are a **CPU-only worst case** (a real
  quantized kernel and iGPU offload do much better). Treat the *decode* column as
  a solid first-order guide and prefill/TTFT as rough until Phase 4 measures them.

### If numbers differ

| You see… | Meaning |
|---|---|
| `Reached steady state: no` | Probe was too short to fully throttle — re-run with `--duration 60`. |
| `Throttling observed: no` | Good cooling / already-warm chip; sustained ≈ peak in this window. |
| `Source: cache` | Reusing a prior record for this hardware; add `--refresh` to remeasure. |
| Lower bandwidth than Phase 1's probe | Expected — this one is multi-threaded/aggregate and honest about contention. |

---

## 5. Verify it's working (self-test)

```bash
conda activate aria
python -m pytest tests/ -q
```

Expected: all pass (Phase 1 + Phase 2). The suite takes ~1 minute because it runs
the real bandwidth/compute probes several times (it skips the sustained probe).

---

## 6. What the record is *for*

The JSON record (`python cli.py calibrate --json`) is ground truth for the next
phase:

- **Phase 3 (Resource Manager)** turns the measured bandwidth, compute, sustained
  ratio, and finalized class into concrete memory budgets, a chosen model tier,
  context length, and thread count.
- **Phase 4 (Inference)** re-calibrates with the real backend, replacing the
  roofline estimates with measured decode/prefill throughput — behind this same
  `CalibrationRecord` contract.
