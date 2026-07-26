# ARIA Phase 8 — Optional Extensions & Self-Tuning: Usage & Expected Behaviour

Operator guide for **Phase 8**, the final phase: the optional extensions, and the
harness that decides — by measurement on *your* machine — which of them to turn on.

> **The rule.** An extension runs only if it clears its Capability-Class floor
> **and** beat the baseline here by ≥5%. Nothing is enabled by default because it
> sounds good; it is enabled because it was faster on this hardware.

---

## 1. Tune your machine

```bash
conda activate aria
python cli.py tune              # benchmark every extension, save the decisions
python cli.py tune --show       # show the saved decisions
python cli.py tune --json       # full report with baselines and deltas
```

The decisions land in `data/tuning/<fingerprint>.json` and are consulted by every
later `plan`, `chat`, `serve`, and `agent` run. Re-run `tune` after a hardware
change or a backend swap.

Takes several minutes: it loads the model, runs paired baseline/extension
benchmarks, and (if a draft model is provisioned) measures speculative decoding.

**Run it on an otherwise idle machine.** These are timing benchmarks; a
background compile or a busy browser will depress the baselines and skew the
verdicts.

---

## 2. What gets measured

| Extension | Measured against | Class floor |
|---|---|---|
| `speculative_decoding` | decode tok/s, with a tier-XS draft verifying for your tier | C0 |
| `hyde` | retrieval latency + how many retrieved chunks change | C2 |
| `multi_hop` | retrieval latency + chunks the single query missed | C3 |
| `igpu_offload` | prefill **and** decode tok/s, iGPU vs CPU | — |
| `task_adapters` | (mechanism only — no adapter is manifested) | C2 |

To benchmark speculative decoding you need the draft model:

```bash
python cli.py provision --tier XS      # ~0.4 GB
```

---

## 3. Results on your machine

Your host is **class C0, tier M (Qwen2.5-3B)** with a **Radeon 740M** iGPU.

### iGPU offload — a large win, enabled ✓

Building a Vulkan llama.cpp for your Radeon 740M produced the biggest single
improvement in the whole project:

| | CPU only | iGPU (Radeon 740M) |
|---|---|---|
| **Prefill** | ~250–490 tok/s | **~1390–1800 tok/s** (+180% to +600%) |
| **Decode** | ~9.5–10 tok/s | **~40–62 tok/s** (+320% to +520%) |

Ranges, not single numbers, because repeated runs varied that much with thermal
state and background load — the direction is unambiguous and repeatable, the exact
multiplier is not. That turns the TTFT problem flagged back in Phase 3 into a
non-issue and makes answers several times faster to read. The Session Plan now
routes generation to the iGPU automatically (`igpu_offload_layers: 99`).

One honest observation worth recording: the measured iGPU decode rate implies more
memory bandwidth than Phase 2's CPU memcpy probe reported (~20 GiB/s). Both
numbers are real — they say the **CPU cannot saturate this machine's memory bus,
while the iGPU comes much closer**. That is a good argument for the spec's
insistence on measuring each compute target separately rather than deriving one
from the other.

**Important:** your laptop also has an RTX 3050. llama.cpp's default split mode
would have quietly spread layers across *both* GPUs — ARIA explicitly excludes
discrete GPUs (§5, they have private VRAM outside the unified-memory model), so
the backend pins `split_mode=NONE, main_gpu=<iGPU>`. The measured numbers above
are the integrated GPU alone.

To enable this on another machine, see the Vulkan build recipe in
[`environment.yml`](../environment.yml). If the build fails or loses the
benchmark, reinstall the CPU wheel — everything else works unchanged.

### HyDE and multi-hop — disabled ✗

Both work correctly, and both are far too expensive at C0 on CPU-class retrieval:
HyDE adds ~14 s per query (an extra generation pass) and multi-hop ~5 s. They are
also below their C2/C3 class floors. They exist for the stronger machines the same
code runs on unchanged.

### Speculative decoding — measured and rejected ✗

Genuinely benchmarked (both models fit your budget and share a tokenizer), and it
**lost badly: −70% decode at a 32% draft-acceptance rate.** Two honest reasons:

1. **The bar moved.** Speculative decoding exists to rescue slow decode — but the
   iGPU already took decode from ~10 to ~40–60 tok/s, so there is little left to
   win.
2. **This backend can't batch the verify.** The Backend Contract exposes
   `eval`/`sample`, not a multi-position verify, so each rejected batch costs a
   full draft re-prime. That ceiling is a property of the implementation, and it
   is visible in the measurement rather than hidden.

This is the self-tuning rule working exactly as intended: a feature the spec
permits, correctly implemented, was still switched **off** because it made *your*
machine slower.

### Task adapters — mechanism only ✗

Apply/clear is implemented behind the Gateway, but no adapter is published for
this model, and llama.cpp binds a LoRA at load time (so swapping means a reload).
Reported honestly rather than advertised.

---

## 4. Seeing the decisions take effect

```bash
python cli.py plan | grep -A4 "ROUTING"     # shows iGPU routing + offload layers
python cli.py tune --show                    # the raw decisions
python cli.py chat                           # runs with whatever won
```

---

## 5. Self-test

```bash
python -m pytest tests/ -q      # Phases 1–8
```

The Phase 8 tests lock down the governance rule itself: a measured loss disables
a class-eligible feature, a measured win cannot override a class floor, and an
untuned host falls back to class gates alone.
