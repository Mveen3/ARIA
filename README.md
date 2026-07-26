# ARIA — Adaptive Resource-aware Inference Assistant

A fully **on-device, privacy-first AI assistant** (coding + document + general help) that runs entirely on your own laptop — no data ever leaves the machine. Built to run well on mainstream 2024+ laptops with **no dedicated GPU**, using the integrated GPU or NPU when available and the CPU otherwise.

> 🚧 **Status:** Early development. Architecture defined; components being built.

## Why

Cloud coding assistants send your prompts, code, and documents to remote servers. ARIA does the same class of work — answering questions, writing and editing code, searching your own files — but **completely offline**, so your data stays private.

## Key Ideas

- **Fully local.** Zero network activity at runtime. Optional airgap mode.
- **Hardware-adaptive.** Detects CPU / RAM / iGPU / NPU at startup and allocates resources by **percentage** of what's available — same code scales from 8 GB to 64 GB.
- **Backend-abstracted.** Picks the best runtime per device (llama.cpp / OpenVINO / ONNX Runtime) behind one interface.
- **Retrieval over your own data.** Local RAG over your documents and repos (dense + sparse + rerank, adaptive routing).
- **Agentic.** ReAct loop with sandboxed tools (retrieve, read/write file, code search, run code).

## Planned Architecture

```
Interface (CLI / local API / UI)
        │
   Agent Layer  (ReAct · tools · adapters · sandbox)
     ┌──┴──┐
 Retrieval   Inference Backend  (GGUF / OpenVINO / ONNX)
     └──┬──┘
  Resource Manager  (percentage budgets · tier selection · degradation)
        │
  Hardware Profiler  (CPU · RAM · iGPU · NPU · disk)
        ▲
  Benchmarking & Self-Tuning
```

Full specification: [`docs/ARIA_Architecture.md`](docs/ARIA_Architecture.md)

## Project Structure

```
aria/
├── profiler/          # hardware detection
├── resource_manager/  # percentage budgets, tier selection, degradation
├── inference/         # runtime abstraction, adapters, speculative decoding
├── retrieval/         # embedding, dense + sparse index, fusion, rerank, router
├── ingestion/         # extractors, chunkers, incremental indexing
├── agent/             # ReAct controller, tools, adapter router, sandbox
├── interface/         # CLI, local HTTP API, optional UI
├── benchmark/         # on-device calibration
├── config/            # policy configuration (percentages, tiers, gates)
└── data/              # local models, indices, logs (gitignored)
```

## Roadmap

- [x] **Phase 1** — Hardware profiler → Capability Profile
- [x] **Phase 2** — Calibration → measured throughput + sustained-load probe, finalized class
- [x] **Phase 3** — Resource manager → Session + Provisioning plans (fractional budgets, degradation ladder, watchdog)
- [x] **Phase 4** — Inference backend (mandatory GGUF/llama.cpp CPU path) + Model Registry, Prefix-KV, re-calibration
- [x] **Phase 5** — Ingestion + retrieval (dense + sparse + RRF fusion, compatibility guard, incremental)
- [x] **Phase 6** — Agent layer (bounded ReAct loop + tools in an OS-enforced bubblewrap sandbox)
- [x] **Phase 7** — Interfaces (interactive chat, loopback HTTP API, local web UI)
- [x] **Phase 8** — Optional extensions + self-tuning (speculative decoding, adapters, HyDE/multi-hop, **iGPU/Vulkan backend**)

**All eight phases are implemented.** ARIA runs end-to-end on-device: it profiles
the host, measures it, plans against it, downloads the model that fits it, indexes
your files, answers with sandboxed tools, serves three local front-ends, and tunes
its optional features by benchmarking them on your hardware.

## Getting Started

**Phases 1–3 are implemented and runnable now** — host detection, calibration, and
resource planning. No models, no network; local and read-only (only small local
caches/plans are written).

```bash
git clone https://github.com/Mveen3/ARIA
cd aria

# Create the Conda environment (tracked in environment.yml) and activate it
conda env create -f environment.yml
conda activate aria

# Phase 1 — Hardware Profiler
python cli.py profile            # host Capability Profile

# Phase 2 — Calibration (~30s all-core sustained-load probe; --no-sustained to skip)
python cli.py calibrate          # measured throughput + finalized Capability Class

# Phase 3 — Resource Manager
python cli.py plan               # Session Plan (budgets, tier, context, routing)
python cli.py plan --provisioning        # pinned Provisioning Plan
python cli.py plan --available-gib 1.5   # watch graceful degradation

# Phase 4 — Inference (downloads the tier your machine selected, then runs offline)
python cli.py provision          # download + verify the model for this machine (~1.8 GB for M)
python cli.py generate "Explain a Merkle tree in two sentences."
python cli.py recalibrate        # measure real throughput, replace the estimates

# Phase 5 — Knowledge & Retrieval (index your own docs/code, then search)
python cli.py index . --name aria                    # ingest a folder (incremental)
python cli.py search "how does the memory watchdog work" --name aria

# Phase 6 — Agent (reason-act loop: inference + retrieval + sandboxed tools)
python cli.py agent "How does the Index Compatibility Guard work?"
python cli.py agent "Compute the 20th Fibonacci number by running Python."

# Phase 7 — Interfaces: interactive chat, or the local web UI + HTTP API
python cli.py chat               # multi-turn terminal chat (Ctrl-C cancels a turn)
python cli.py serve --open       # loopback API + local web UI (127.0.0.1 only)

# Phase 8 — Self-tuning: benchmark optional extensions, enable only what wins here
python cli.py tune               # measures speculative decoding, HyDE, multi-hop, iGPU
python cli.py tune --show        # the saved decisions

python -m pytest tests/          # self-test (Phases 1–8)
```

`python cli.py` with no subcommand still runs `profile` (backward compatible).
Each read-only subcommand also supports `--json`.

- **Usage & expected behaviour:** [`docs/PHASE1_USAGE.md`](docs/PHASE1_USAGE.md) · [`docs/PHASE2_USAGE.md`](docs/PHASE2_USAGE.md) · [`docs/PHASE3_USAGE.md`](docs/PHASE3_USAGE.md) · [`docs/PHASE4_USAGE.md`](docs/PHASE4_USAGE.md) · [`docs/PHASE5_USAGE.md`](docs/PHASE5_USAGE.md) · [`docs/PHASE6_USAGE.md`](docs/PHASE6_USAGE.md) · [`docs/PHASE7_USAGE.md`](docs/PHASE7_USAGE.md) · [`docs/PHASE8_USAGE.md`](docs/PHASE8_USAGE.md)
- **Technical explanations:** [`docs/PHASE1_TECHNICAL.md`](docs/PHASE1_TECHNICAL.md) · [`docs/PHASE2_TECHNICAL.md`](docs/PHASE2_TECHNICAL.md) · [`docs/PHASE3_TECHNICAL.md`](docs/PHASE3_TECHNICAL.md) · [`docs/PHASE4_TECHNICAL.md`](docs/PHASE4_TECHNICAL.md) · [`docs/PHASE5_TECHNICAL.md`](docs/PHASE5_TECHNICAL.md) · [`docs/PHASE6_TECHNICAL.md`](docs/PHASE6_TECHNICAL.md) · [`docs/PHASE7_TECHNICAL.md`](docs/PHASE7_TECHNICAL.md) · [`docs/PHASE8_TECHNICAL.md`](docs/PHASE8_TECHNICAL.md)

## Privacy

After a one-time setup that downloads models, ARIA makes **no network calls** to answer requests. Models, indices, documents, and history stay on your disk. You choose which folders are indexed and which the assistant may touch.

## License

TBD.
