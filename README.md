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

- [ ] Hardware profiler → capability profile
- [ ] Resource manager → runtime plan (percentage math + degradation ladder)
- [ ] Inference backend (CPU/GGUF path first, then iGPU, then NPU)
- [ ] Ingestion + retrieval pipeline
- [ ] Agent layer (ReAct + sandboxed tools)
- [ ] Interfaces (CLI, local API)
- [ ] Benchmarking & self-tuning

## Getting Started

> Setup instructions will be added as components land.

```bash
git clone https://github.com/<your-username>/aria.git
cd aria
# (environment setup — coming soon)
```

## Privacy

After a one-time setup that downloads models, ARIA makes **no network calls** to answer requests. Models, indices, documents, and history stay on your disk. You choose which folders are indexed and which the assistant may touch.

## License

TBD.
