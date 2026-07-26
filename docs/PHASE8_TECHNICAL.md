# ARIA Phase 8 — Optional Extensions & Self-Tuning: Technical Explanation

What Phase 8 implements and why. Section numbers (`§n`) refer to
`Ref_Matarials/ARIA_Architecture.md`.

Phase 8 is **Build Order step 8** (§32), the final phase:

> *Optional extensions → speculative decoding, task adapters, HyDE, multi-hop,
> and any additional backends, each gated by Capability Class and measured
> benefit.*

---

## 1. The governing idea: nothing is on because it sounds good

Every earlier phase added capability. Phase 8 adds *optional* capability, and the
spec is unusually strict about it — an extension may run only if **both**:

1. the **Capability Class** meets the extension's minimum (§21, §24), and
2. it demonstrated **measured benefit on this host** (§21: "enabled only if …
   Calibration shows a net token-rate gain"; §32: "gated by Capability Class and
   measured benefit").

So Phase 8 is really two things: the extensions themselves, and a **self-tuning
harness** that decides their fate by measurement. This is the sharpest expression
of the whole project's premise — the same code base enables different features on
different machines, because it *measured* them there.

```
benchmark/
├── models.py   # ExtensionResult / TuningReport — the decision record
└── tuner.py    # runs each extension vs a baseline; persists the verdicts
```

The verdicts are written to `data/tuning/<fingerprint>.json` and consulted by
`resource_manager.session.resolve_features()`, so the chain from *measurement* to
*runtime behaviour* is one auditable path.

---

## 2. Speculative decoding (`inference/speculative.py`, §21)

**The mechanism.** Decode is memory-bandwidth-bound (§15): every token streams
the entire weight set. A tier-XS draft (0.4 GiB) streams ~6× less than the tier-M
target (2.4 GiB), so it can propose tokens cheaply. The target then verifies `k`
proposals, and every proposal it agrees with is a token it would have produced
anyway — so speculation changes *speed*, never *output*.

**Correctness by construction.** `_verify()` accepts a drafted token only when it
equals the target's own choice at that position; on the first disagreement the
target's token wins and the rest of the batch is discarded. The emitted sequence
is exactly the target's greedy sequence. `SpeculativeStats` records the acceptance
rate, which is what determines whether the trade actually paid.

**Tokenizer identity is enforced, not assumed** (§21). `verify_tokenizer_compatibility`
compares vocab size, tokenizer model, and EOS id, and raises
`TokenizerMismatchError` otherwise — a draft with a different vocabulary would
make verification meaningless. Qwen2.5-0.5B and Qwen2.5-3B share a tokenizer,
which is why the tier table maps cleanly onto a draft/target pair.

**Memory gate.** Both models must fit `0.60 × B` with the safety factor (§21).
On this host: 2.4 + 0.4 GiB × 1.25 = 3.5 GiB against a ~4.5 GiB generation
budget — it fits, so the benchmark is meaningful rather than theoretical.

**Honest limitation.** The Backend Contract exposes `eval`/`sample`, not a
batched multi-position verify. Verification therefore walks proposals one target
pass at a time, which captures the *draft* savings but not the full batching win
a native `llama_decode` implementation would get. That ceiling is visible in the
measured number, and it is exactly why the spec insists on measuring rather than
assuming.

---

## 3. Retrieval extensions (`retrieval/extensions.py`, §24)

Both are implemented **behind the Query Pipeline contract** (§32 extension
points) — they transform the query before retrieval and merge results after,
without changing the Retriever's interface.

**HyDE.** A user's question and the document answering it often share little
vocabulary. `hyde_expand()` has the model draft a short hypothetical answer; that
text *looks like* the target document, so its embedding lands nearer the right
chunks. We retrieve on "query + hypothetical" so the original intent survives.
Cost: one extra inference pass — which is precisely why §24 gates it to classes
"where the latency budget allows".

**Multi-hop.** `decompose()` splits a multi-part question into sub-questions;
each is retrieved independently and the lists are merged by RRF
(`merge_multihop`), de-duplicated by chunk id. Rank-based fusion again, because
per-sub-question scores are not comparable but ranks are. Cost: one decomposition
pass plus N retrievals.

---

## 4. Task adapters (§21)

`InferenceGateway.apply_adapter()` / `clear_adapter()` are now real: llama.cpp
binds a LoRA at model-load time, so switching adapters reloads the model with the
same recorded settings and evicts the Prefix-KV cache (KV computed under the old
weights is invalid). The Gateway's interface is unchanged whether an adapter is
active or not — the §21 invariant.

What is *not* shipped is an adapter file: none is manifested for this model, and
on a machine where loading takes seconds, per-turn hot-swapping is not free. The
tuner reports this plainly rather than pretending the feature is available.

---

## 5. iGPU / additional backend (§15, §19)

The Backend Contract already abstracted this, so no interface changed. Two
concrete additions:

- `GGUFBackend.supports_gpu_offload()` asks llama.cpp whether the *installed
  build* can offload at all, and `load()` forces `gpu_layers = 0` when it cannot.
  Without this, a plan could specify an offload the runtime silently ignores —
  precisely the dishonesty §10's accelerator rule forbids.
- The tuner reports iGPU offload as **present-but-unusable** on a CPU-only wheel,
  with the exact remedy, instead of claiming an acceleration path that does not
  exist.

**Build attempt, and what it showed.** A Vulkan-enabled llama.cpp was built from
source against this machine's Radeon 740M (all deps from conda — no system
packages, no sudo). The exercise surfaced three real constraints worth recording:
conda-forge's `vulkan-headers` (1.3.231) predates the `CooperativeMatrixKHR`
symbols current llama.cpp requires (fixed with official Khronos 1.4.313 headers);
the shader compile needs SPIRV C++ headers on the include path *without*
shadowing the newer Vulkan ones; and a 12-way parallel compile exhausts RAM on a
14 GiB machine, so build parallelism must be capped. See PHASE8_USAGE.md for the
outcome and how to enable the iGPU path.

The important architectural point: **whether the iGPU is used is a measured
decision, not a build-time assumption.** Even with a Vulkan build installed, the
Session Plan routes decode to the CPU (bandwidth-bound, shared DRAM) and would
only offload prefill if the benchmark showed a win — §15's routing rule.

---

## 5b. Where the decision actually takes effect

A gate that nothing reads is decoration, so each measured decision has a concrete
runtime consumer:

| Decision | Consumed by |
|---|---|
| `igpu_offload` | `resolve_routing()` → `SessionPlan.routing.igpu_offload_layers` → `GGUFBackend.load()` |
| `speculative_decoding` | `InferenceEngine.load()` → `Gateway.enable_speculative()` (degrades silently if the draft is missing) |
| `hyde` | `Retriever.retrieve()` expands the query before dense search |
| `multi_hop` | `Retriever.retrieve()` decomposes, retrieves per sub-question, merges by RRF |
| `task_adapters` | `Gateway.apply_adapter()` — mechanism only; no adapter is manifested |

## 6. How the decision reaches runtime

```
tune  →  benchmark/tuner.py  →  data/tuning/<fingerprint>.json
                                        │
resource_manager.planner._measured_gates()
                                        ▼
             resolve_features(config, class, measured)
                     ↑ class gate            ↑ measured gate
                                        ▼
                              SessionPlan.features
                                        ▼
                    Orchestrator / Retriever / Gateway
```

Three properties are locked down by tests:

| Rule | Test |
|---|---|
| A measured loss disables a class-eligible feature | `test_measured_loss_disables_a_class_eligible_feature` |
| A measured win cannot override the class gate | `test_measured_win_cannot_override_the_class_gate` |
| An untuned host falls back to class gates alone | `test_untuned_host_falls_back_to_class_gates` |

The third matters: absence of a measurement is not evidence against a feature, so
ARIA does not disable something merely because it has not been benchmarked yet.

---

## 7. How this satisfies the Phase-8 acceptance bar

| Requirement (§21, §24, §32) | Where it's met |
|---|---|
| Speculative decoding with tokenizer verification | `inference/speculative.py`; `test_incompatible_draft_is_refused` |
| Draft + target must both fit the budget | `_bench_speculative` memory gate |
| Speculation never changes output | greedy verification; `test_speculative_rejects_on_divergence` |
| Task adapters behind the Gateway, interface unchanged | `apply_adapter` / `clear_adapter` |
| HyDE and multi-hop behind the Query Pipeline contract | `retrieval/extensions.py` |
| Additional backend behind the Backend Contract | `supports_gpu_offload` + offload clamping |
| **Each gated by class AND measured benefit** | `benchmark/tuner.py` + `resolve_features` |
| Decisions are explainable | every `ExtensionResult` carries baseline, delta, and reason |

---

## 8. Deliberate limitations

- **Verification is not batched.** See §2 above; caps the achievable speculative
  gain on this backend.
- **No adapter artifacts.** Mechanism only, reported honestly.
- **HyDE/multi-hop are expensive on a C0 CPU host** — which the measurement shows
  rather than hides. They exist for the higher-class machines the same code will
  run on unchanged.
- **The benchmark's retrieval-quality signal is "chunks changed", not relevance.**
  Measuring true relevance needs labelled queries, which a single-user tool does
  not have; the latency cost is measured exactly, and the class gate carries the
  quality judgement.
