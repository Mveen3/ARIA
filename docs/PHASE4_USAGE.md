# ARIA Phase 4 — Inference Subsystem: Usage & Expected Behaviour

Operator guide for **Phase 4**: the **Inference Subsystem**. This is the first
phase that downloads a real model and actually generates text on your machine,
entirely offline after the one download.

> **What Phase 4 does.** Downloads the GGUF model **your Resource Manager
> selected for this machine** (integrity-verified), loads it through the stable
> Inference Gateway under your Session Plan (context length, thread count), and
> generates — streaming tokens, reusing the system-prompt KV across turns
> (Prefix-KV), and measuring real throughput so it can replace Phase 2's
> estimates.

> **Nothing is hard-coded to your device.** The manifest lists a model per tier;
> your machine pulls **M (~3B Qwen2.5)** only because the Resource Manager
> computed M from your profile + calibration. A different machine pulls a
> different tier from the same command.

---

## 1. One-time provisioning (the only network step)

```bash
conda activate aria

# Downloads + SHA-256-verifies the model for THIS machine's tier (~1.8 GB for M).
python cli.py provision
```

- The download is **resumable** — if your connection drops, just run it again and
  it continues from where it stopped.
- It verifies the file against a hash pinned from Hugging Face; a corrupt/tampered
  file is rejected and deleted, never loaded.
- Stored in `data/models/` (gitignored). After this, **no network is used** to
  generate. Provision a specific tier with `--tier S` if you want a smaller one.

---

## 2. Generate

```bash
# Answer a prompt on-device (loads the plan's model, streams the answer)
python cli.py generate "Explain what a Merkle tree is in two sentences."

# Control length / system prompt
python cli.py generate --max-tokens 200 "Write a haiku about local software."
python cli.py generate --system "You are a terse expert." "Define idempotence."
```

You'll see the answer stream token by token, then a `[stats]` line with the
measured prefill/decode throughput and whether the system-prompt prefix was
served from the KV cache.

---

## 3. Re-calibrate (close the self-optimizing loop)

```bash
python cli.py recalibrate
```

This runs a short measured generation and **replaces Phase 2's roofline estimate
for your tier with the real number**, re-caching the Calibration Record. The next
`python cli.py plan` then resolves context/tier from *measured* throughput instead
of an estimate — the loop Profile → Calibrate → Plan → Run → Re-calibrate.

---

## 4. Expected behaviour on your machine

Your **Ryzen 7 7445HS (6 cores, class C0)** runs the **M-tier Qwen2.5-3B** model:

- **`provision`** downloads ~1.8 GiB once and prints `verified … (sha256 OK)`.
- **`generate`** loads the model in a few seconds, then streams the answer.
  Measured on this host: **decode ≈ 10 tok/s, prefill ≈ 60–95 tok/s** for the 3B
  Q4_K_M model on 4 threads. Example:

  ```
  $ python cli.py generate "In one sentence, what is a Merkle tree?"
  [generate] class C0 · tier M · ctx 2048 · 4 threads · loading model…
  A Merkle tree is a data structure that allows efficient verification of the
  integrity of large data sets by hashing and aggregating data in a tree.
  [stats] prefill 65.0 tok/s (63 tok) · decode 10.1 tok/s (37 tok) · prefix-cache hit: False
  ```

- **Prefix-KV reuse:** the first turn shows `prefix-cache hit: False`; a second
  turn with the same system prompt shows `True` and a faster time-to-first-token,
  because the system-prompt KV is restored instead of recomputed.
- **`recalibrate`** on this host printed:

  ```
  Tier M — measured on this host (replaces the roofline estimate):
    decode  : estimated 5.6 tok/s  →  measured 9.8 tok/s
    prefill : estimated 19.8 tok/s →  measured 95.9 tok/s
  ```

  The real numbers beat Phase 2's conservative roofline (prefill especially —
  quantized kernels far outrun the float32 estimate, exactly as flagged). Your
  subsequent `plan` runs now use the measured values.

### Reality check: this is a small model on a CPU

The M-tier 3B model is what fits your machine's C0 budget honestly. It's capable
for concise Q&A, drafting, and simple coding help, but it is not a frontier
model, and CPU decode is measured-in-single-digits tok/s, not instant. That's the
truthful envelope of a fully-local assistant on this hardware — and it's exactly
what the Resource Manager sized it to.

---

## 5. Self-test

```bash
conda activate aria
python -m pytest tests/ -q
```

Registry integrity, refusal, and Prefix-KV tests always run. The two
model-dependent tests (real load + generation, prefix-cache reuse) run once
you've `provision`ed and skip otherwise.

---

## 6. What this feeds

- **Phase 5 (Retrieval)** will put retrieved chunks into the stable prefix, so
  the Prefix-KV cache pays off across a document conversation.
- **Phase 6 (Orchestrator)** drives this exact Gateway in a reason–act loop,
  using the `TOOL_CALL` / `FINAL_ANSWER` stream boundaries to dispatch tools.
