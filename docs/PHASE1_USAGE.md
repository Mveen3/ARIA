# ARIA Phase 1 — Hardware Profiler: Usage & Expected Behaviour

This is the operator guide for **Phase 1** of ARIA: the **Hardware Profiler**.
It explains how to run it, what it does to your machine, and exactly what you
should expect to see when you run it on **your** laptop.

> **What Phase 1 is (and isn't).** Phase 1 only *looks at* your hardware and
> prints a report (the "Capability Profile"). It does **not** download models,
> load any AI, index your files, or make network calls. It is read-only and
> finishes in about a second. Everything else in the ARIA roadmap (inference,
> retrieval, the assistant itself) arrives in later phases and consumes the
> profile this phase produces.

---

## 1. Requirements

- **Conda** (Miniconda/Anaconda) — the project is managed through a Conda
  environment, tracked in [`environment.yml`](../environment.yml).
- **Python 3.11** (pinned by `environment.yml`).
- **`psutil`** — the only hard runtime dependency; installed by the env.
- **`numpy`** — installed by the env. It upgrades the memory-bandwidth probe to
  a STREAM-triad cross-check (the probe reports the *better* of memcpy/triad),
  and it is needed by ARIA's later phases anyway. Not strictly required for the
  profiler to run.

Linux is the fully-supported platform for detection (it reads `/proc`, `/sys`,
and `lspci`). macOS and Windows run too, but some fields (ISA flags, NPU) are
reported conservatively rather than fully enumerated.

---

## 2. Install (Conda)

From the project root (`/home/mveen/Documents/aria`):

```bash
# Create the environment from the tracked manifest, then activate it.
conda env create -f environment.yml
conda activate aria

# Optional: register the `aria-profile` console command (editable install).
pip install -e .
```

If the `aria` environment already exists and you changed `environment.yml`,
update it in place instead:

```bash
conda env update -f environment.yml --prune
```

> **Why Conda and not a bare `pip install`?** Per the project convention,
> dependencies are managed through Conda for a reproducible environment. The
> single source of truth is `environment.yml`; recreating from it gives every
> machine the same Python and package builds.

---

## 3. Run it

Always run inside the activated `aria` environment (`conda activate aria`).
Three equivalent ways to produce the report:

```bash
# 1) Run the script directly
python cli.py

# 2) The installed console command (after `pip install -e .`)
aria-profile

# 3) JSON output — this is the machine-readable form later phases consume
python cli.py --json
```

### Useful flags

| Flag | Effect |
|---|---|
| `--json` | Emit the profile as JSON instead of the human report. |
| `-o FILE` / `--output FILE` | Write the output to a file instead of the screen. |
| `--no-bandwidth` | Skip the memory-bandwidth micro-probe (makes the run instant). |
| `--data-path DIR` | Report disk facts for a specific volume (e.g. where models will live). |
| `--indent N` | JSON indent width (`0` = compact single line). |

Examples:

```bash
python cli.py --json -o my_profile.json     # save the machine-readable profile
python cli.py --no-bandwidth                # fastest run, skips the probe
python cli.py --data-path /mnt/models       # check free space on another disk
```

---

## 4. What it does to your system

- **Reads only.** It reads CPU flags (`/proc/cpuinfo`), memory counters, GPU
  info from `/sys/class/drm` and `lspci`, disk free space, and thermal-sensor
  listings. It writes nothing except the report you asked for.
- **Runs one small memory probe.** To measure real memory bandwidth it allocates
  two temporary buffers (~128 MB total, auto-shrunk on low-RAM machines) and
  copies between them for a fraction of a second, then frees them. This briefly
  uses one CPU core. Skip it with `--no-bandwidth` if you prefer.
- **Makes no network calls.** Nothing leaves the machine. (Consistent with
  ARIA's privacy model — network is only ever used in the later, explicit
  provisioning step, never here.)

---

## 5. Expected behaviour on your machine

Your laptop is an **AMD Ryzen 7 7445HS (Radeon 740M iGPU) with an NVIDIA RTX
3050 discrete GPU, ~14.4 GiB RAM, NVMe SSD**. When you run `python cli.py`
you should see a report very close to this (numbers like available RAM and
bandwidth vary slightly run-to-run):

```
====================================================================
 ARIA — Host Capability Profile (Phase 1: Hardware Profiler)
====================================================================
  Schema                     profile.v1
  Provisional class          C0
    rationale              6 physical cores and 14.4 GiB RAM meet the C0 envelope (§5).
                           Short of C1 by: 8 cores, 15 GiB RAM.

CPU
  Vendor / model             AMD — AMD Ryzen 7 7445HS w/ Radeon 740M Graphics
  Cores                      6 physical / 12 logical
  ISA features               AVX2[present], AVX-512[present], AMX[absent]

MEMORY
  Total / available          14.4 GiB / ~7 GiB
  Bandwidth (measured)       ~24 GiB/s  [bytearray-memcpy, confidence: moderate]

INTEGRATED GPU
  Vendor / model             AMD — [AMD/ATI] HawkPoint2      (this is the Radeon 740M)
  Compute APIs               Vulkan, OpenCL
  Usable by a backend        no

OTHER GPUs (detected)
  discrete                   NVIDIA — GeForce RTX 3050 Mobile   [OUT OF SCOPE]

NPU
  Present                    no

DISK
  Free space                 ~336 GiB      Storage class: ssd    mmap viable: yes

INFERENCE BACKENDS
  llama.cpp / OpenVINO / ONNX Runtime    not installed

COMPUTE TARGETS
  Usable: NONE (no backend can drive any target yet)
  All detected:
    ✗ CPU (AVX-512)     Present but unusable: no inference backend installed yet.
    ✗ iGPU (Vulkan)     Present but unusable: no installed backend targets it.
```

### How to read that — the important, deliberate parts

- **Provisional class `C0`.** ARIA grades hosts C0–C3 (§6 of the architecture).
  Your machine has 6 physical cores and ~14.4 GiB RAM. The C1 ("runs well")
  envelope wants **8 cores and 16 GB**, so by the spec's strict, honest rules
  you land at **C0** — just short of C1 on both cores and RAM. The label is
  *provisional*; Phase 2 (Calibration) confirms it against measured throughput.
  This is the spec's "honest capability" principle in action: it will not
  advertise a class the hardware doesn't strictly meet.

- **`Usable by a backend: no` everywhere, `Usable compute targets: NONE`.** This
  is **correct and expected at Phase 1**, not a bug. Your AVX-512 and your iGPU
  are physically *present*, but Phase 1 ships no inference engine to use them —
  the mandatory GGUF backend lands in **Phase 4**. The Profiler refuses to claim
  a capability is usable until something can actually use it ("present-but-
  unusable" reporting, §10). Once you install a backend later, the same command
  will start listing usable targets.

- **The NVIDIA RTX 3050 is shown but marked `OUT OF SCOPE`.** ARIA's whole design
  targets the *integrated* GPU, which shares system RAM. A discrete GPU has its
  own private VRAM and falls outside that unified-memory model, so it is detected
  honestly but excluded from ARIA's compute targets.

- **Measured memory bandwidth (~20–24 GiB/s).** This is *measured on your
  machine*, not read from a spec sheet — because on integrated-memory laptops the
  model's token-generation speed is bound by memory bandwidth. The probe runs a
  memcpy stream and (since numpy is in the env) a STREAM triad, then reports the
  **better** of the two. It is a single-threaded, conservative proxy (a real
  floor); Phase 2 refines it with actual workloads.

- **No integrated NPU.** The Ryzen 7 7445HS has an XDNA NPU on paper, but no
  kernel `accel` device is present on your system, so there is no usable NPU path
  from software today. The Profiler reports it absent rather than pretending.

### If you ran it and something differs

| You see… | Meaning |
|---|---|
| `class below-minimum` | Host is under ARIA's C0 floor; the full system would refuse to start. |
| `Bandwidth: not measured` | The probe couldn't allocate buffers (very low free RAM). Harmless here. |
| `Storage class: hdd` warning | Model/index volume is a spinning disk; an SSD is recommended. |
| An iGPU line becomes `✓` | You installed a backend that can drive it — expected in Phase 4+. |

---

## 6. Verify it's working (self-test)

A small smoke test checks the profile's contract (immutability, JSON-
serializability, deterministic classification, and the honesty rules). `pytest`
is already in the `aria` environment:

```bash
conda activate aria

# With pytest:
python -m pytest tests/ -q

# Or without pytest:
python tests/test_profiler_smoke.py
```

Expected: all checks report `PASS` / pytest reports all passed.

---

## 7. What the output is *for*

The JSON profile (`python cli.py --json`) is the **ground-truth contract** the
rest of ARIA consumes:

- **Phase 2 (Calibration)** measures real throughput per compute target and
  finalizes the Capability Class.
- **Phase 3 (Resource Manager)** turns the profile's memory total, bandwidth,
  and targets into concrete budgets and a model-tier choice.

So Phase 1 working correctly means: *the numbers above are true, honest, and
machine-readable.* That's the whole deliverable for this phase.
