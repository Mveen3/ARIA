# ARIA Phase 1 — Hardware Profiler: Technical Explanation

This document explains **what was implemented in Phase 1 and why**, at the level
where you can read the code and understand each decision. It maps every piece to
the architecture specification (`Ref_Matarials/ARIA_Architecture.md`), whose
section numbers are cited as `§n`.

Phase 1 corresponds to **Build Order step 1** (§32):

> *Hardware Profiler → verifiable Capability Profile on the target machine,
> including a working memory-bandwidth probe and correct present-but-unusable
> reporting.*

Those three clauses — **verifiable profile**, **bandwidth probe**, **honest
present-but-unusable reporting** — are the acceptance bar, and everything below
exists to hit it.

---

## 1. The one idea to hold onto

The Profiler is the **only** component allowed to touch OS- and vendor-specific
detection (§10). Every later phase treats its output — the **Capability
Profile** — as immutable ground truth and never re-derives hardware facts. So
the Profiler has exactly two jobs:

1. **Detect the truth** about this host (and *measure* the parts that can't be
   trusted from spec sheets).
2. **Refuse to overstate it** — never guess, and never call a capability
   "usable" unless something can actually use it.

Two spec rules encode job #2, and understanding them explains most of the code:

- **ISA rule (§10):** a CPU instruction-set feature is reported *usable* only if
  it is genuinely present **and** an installed backend can exploit it.
- **Accelerator rule (§10):** an iGPU/NPU that no installed backend can target is
  reported *present-but-unusable* and excluded from the usable compute-target
  list.

Because Phase 1 ships **no** inference backend (those arrive in Phase 4+), the
correct output on a clean install is: hardware present, but **nothing usable
yet**. The code is built so that this falls out naturally instead of being a
special case.

---

## 2. Code map

```
aria/                           (repo root — matches the top-level README layout)
├── cli.py                     # argparse entry point (`aria-profile`, `python cli.py`)
└── profiler/
    ├── models.py              # frozen dataclasses = the immutable Capability Profile
    ├── util.py                # safe file reads, command runner, module detection
    ├── platform_info.py       # OS / arch / python (privacy-minimal)
    ├── cpu.py                 # cores, clocks, ISA-feature *presence*
    ├── bandwidth.py           # the measured memory-bandwidth micro-probe
    ├── memory.py              # RAM totals/available/swap + bandwidth
    ├── gpu.py                 # iGPU vs discrete classification + compute APIs
    ├── npu.py                 # kernel accel-device detection
    ├── disk.py                # free space, SSD/HDD, mmap viability
    ├── thermal.py             # sensor availability (reading temps is Phase 2)
    ├── backends.py            # which inference engines are installed  ← drives "usable"
    ├── compute_targets.py     # normalized usable-target list (provisional order)
    ├── classify.py            # provisional Capability Class C0–C3
    └── profiler.py            # orchestrator: runs all of the above, applies rules
```

`profiler/` sits directly at the repo root, as siblings to the `resource_manager/`,
`inference/`, `retrieval/`, `agent/`, `interface/`, etc. directories later phases
will add — matching the project structure already declared in the root
`README.md`, rather than nesting everything inside an extra `aria/` package
directory. `cli.py` is a thin stand-in for the real Interface Layer (§27, Phase 7);
it will move into `interface/` once that phase is built.

The dependency direction is strictly one-way: detection modules know nothing
about each other; only `profiler.py` composes them and applies the cross-cutting
rules. That mirrors the spec's "contract-driven modularity" principle (§4).

---

## 3. The data model — immutability by construction (`models.py`)

The spec's key invariant for this phase (§11) is: *the Capability Profile is
immutable once produced.* Rather than enforce that with discipline, it is
enforced **structurally**:

- Every structure is a `@dataclass(frozen=True)` — assigning to a field after
  construction raises `FrozenInstanceError`.
- Every collection field is a `tuple`, not a `list` — so you can't append to a
  detected feature set either.

The whole tree is plain data with one helper, `to_dict()` (via
`dataclasses.asdict`), which yields a JSON-safe nested dict. That's what makes
the profile a **contract**: Phase 2/3 can consume it as JSON without importing
ARIA at all.

`CapabilityProfile` carries every §10 field plus the two derived outputs the
spec asks for (§11): the **normalized usable compute-target list** and a
**provisional Capability Class** label. A `warnings` tuple carries human-readable
caveats (e.g. "no backend installed yet").

### Why "usable" is a field, not a computation

Each `ISAFeature`, `GPUInfo`, `ComputeTarget` carries **both** `present` and
`usable` (and GPUs also `in_scope`). Detection sets `present`; the orchestrator
sets `usable`. Keeping them as separate stored booleans is what lets the report
say *"AVX-512 present but unusable"* precisely, which is the exact phrasing the
acceptance bar demands.

---

## 4. Honest detection, module by module

### 4.1 CPU & the ISA rule (`cpu.py`)

- Core counts come from `psutil` (portable). Vendor/model and clocks come from
  `/proc/cpuinfo` and `cpufreq` sysfs on Linux, with a `psutil`/`platform`
  fallback elsewhere.
- **ISA features** are decided *only* from this host's real flags — the Linux
  `flags:`/`Features:` line of `/proc/cpuinfo` — mapped to a small,
  decision-relevant set (`AVX2`, `AVX-512`, `AMX`; `NEON`, `SVE` on ARM). Nothing
  is inferred from the CPU model or marketing tier, satisfying the ISA rule's
  "no ISA feature is assumed from CPU family" clause.
- Crucially, `cpu.py` sets `usable=False` for **every** feature. It reports
  *presence* only. The `usable` upgrade happens later, in one place
  (`profiler.py`), where the backend inventory is known. This keeps the
  "never guess" boundary auditable: detection can't accidentally claim usability.

On your machine this yields `AVX2[present], AVX-512[present], AMX[absent]` — all
`usable=False` at Phase 1 because no backend is installed.

### 4.2 The memory-bandwidth micro-probe (`bandwidth.py`) — the marquee feature

The spec makes memory bandwidth a **first-class, directly-measured** field
(§10, memory-bandwidth rule) because *decode throughput on integrated-memory
hosts is bandwidth-bound* (§15). A spec-sheet number won't do; it must be
measured.

Implementation — the primary path needs no third-party package, so the probe
still works even in a stripped-down environment:

- **Primary method `bytearray-memcpy`.** In CPython, `dst[:] = src` on a
  `bytearray` compiles to a C-level `memcpy`. By making the buffers *much larger
  than the last-level cache* (128 MiB by default, auto-shrunk on low-RAM hosts),
  the copy is forced to hit DRAM, so we're timing real memory traffic, not cache.
  We warm up (to avoid timing first-touch page faults), auto-calibrate the
  iteration count to a stable sub-second window, take the best of a few runs, and
  report `2 × size × iters / seconds` in GiB/s (a copy both reads and writes).
- **Cross-check method `numpy-triad`.** When `numpy` is available (it is, in the
  `aria` env), we also run a STREAM-style triad `a = b + s*c`. One subtlety the
  code is careful about: every array — *including* the temporary holding `s*c` —
  is pre-allocated and pre-faulted, and the operation is done in two steps
  (`multiply` then `add`) inside a calibrated iteration loop. A naive
  `np.add(b, s*c, out=a)` allocates a fresh temporary each call and ends up
  timing the allocator and page-faults, which under-reports bandwidth by ~7×
  (an early version did exactly this and read 3.5 GiB/s instead of ~20).
- **Report the better of the two.** Both methods are conservative lower-bound
  proxies, so `probe_bandwidth()` runs whichever are available and reports the
  **higher** reading. This means having numpy installed can only improve the
  estimate, never degrade it — a plain "prefer triad" policy would have let a
  slower method win.
- **Honesty labelling.** The result records the winning `method`, which methods
  ran, a `confidence` level, and a note. It's single-threaded and conservative —
  deliberately a *floor/proxy*, not a peak — and it says so. Phase 2
  (Calibration) refines it with real inference workloads. This matches the spec's
  "measured, not assumed" and "sustained, not peak" stance (§4, §6).

On your machine this measures **~20–24 GiB/s** (memcpy and triad land close
together; the higher wins) at moderate confidence.

### 4.3 Memory (`memory.py`)

Reports total RAM, **available RAM at read time**, page size, and swap presence.
Available RAM is captured because the Resource Manager (Phase 3) budgets against
`min(RAM_available, RAM_total − reserve)` (§14) to stay a good citizen under real
load — so the Profiler surfaces the live number rather than only the total.

### 4.4 GPU: integrated vs discrete (`gpu.py`)

ARIA's memory model is built around the **integrated** GPU, which shares system
RAM at shared bandwidth (§5, Unified Memory Budget). So this module's real job is
to find the iGPU and its usable compute APIs, and to keep discrete GPUs from
polluting the plan.

- **Enumeration (Linux):** walk `/sys/class/drm/renderD*`, read the PCI
  `vendor`/`device` ids. These sysfs files are **hex** strings like `0x1002`, so
  they're parsed base-16 (a bug caught during testing — base-10 parsing silently
  dropped every GPU). Model names are enriched from `lspci`.
- **Classification:** NVIDIA ⇒ discrete; Intel ⇒ integrated (noted heuristic);
  AMD ⇒ inspect `mem_info_vram_total` and the model name — a big dedicated VRAM
  pool or a discrete family name (`RX`, `Radeon Pro`, …) means discrete, else an
  integrated APU. Your Radeon 740M reports a ~0.5 GiB carve-out ⇒ correctly
  **integrated**; your RTX 3050 ⇒ **discrete**.
- **Scope:** discrete GPUs are reported truthfully but flagged `in_scope=False`
  and excluded from ARIA's compute targets — they have private VRAM and lie
  outside the unified-memory design. (A subtle detail worth knowing: the vendor
  token matcher deliberately avoids the bare token `"ati"` because it is a
  substring of *"CorporATIon"* in NVIDIA's `lspci` line — another bug caught in
  testing.)
- **Compute APIs** (`Vulkan`, `OpenCL`, `Level Zero/SYCL`, `Metal`, `DirectML`)
  are detected by the presence of their loaders/ICDs. Note this reports which
  APIs *exist on the host*, **not** that anything is using them — usability is
  still gated by the backend inventory (accelerator rule).

### 4.5 NPU (`npu.py`)

Modern NPUs surface through the Linux kernel `accel` subsystem
(`/dev/accel/accelN`, `/sys/class/accel`). No accel node ⇒ no user-space NPU path
⇒ reported **absent**. If one exists, the driver name maps to a vendor family
(`intel_vpu` → Intel VPU, `amdxdna` → AMD XDNA). Per the accelerator rule,
`usable` stays `False` unless an NPU execution provider is installed (a Phase 8
concern). Your host has no accel node, so: absent.

### 4.6 Disk (`disk.py`) and Thermal (`thermal.py`)

- **Disk:** free space on the model/index volume, SSD vs HDD (NVMe ⇒ SSD;
  otherwise `/sys/block/<dev>/queue/rotational`), and **mmap viability**. The last
  matters because retrieval memory-maps index bulk by default (§14, §23); a
  RAM-backed filesystem (`tmpfs`) is flagged non-viable, an HDD is flagged slow.
- **Thermal:** only *availability* of thermal/throttle sensors is reported here.
  Actually reading temperatures under sustained load is the Calibration
  Subsystem's job (§10, sustained-load probe, Phase 2). Knowing sensors exist
  tells Phase 2 whether sustained-vs-peak behaviour is even observable.

### 4.7 Backend inventory (`backends.py`) — the linchpin

This module answers *"which inference/encoder engines are actually installed?"*
by probing importability (via `importlib`, without importing heavy state) of
`llama_cpp` (mandatory GGUF backend), `openvino`, and `onnxruntime` (whose
execution providers it also lists). Its output drives every `usable` decision
elsewhere. On a Phase-1 install nothing is installed, which is exactly why the
report honestly shows no usable capability.

---

## 5. Deriving the two outputs (§11)

### 5.1 Normalized usable compute targets (`compute_targets.py`)

Builds a candidate list — CPU always, iGPU/NPU when present — and marks each
`usable` by combining presence with the backend inventory. The **usable** subset
is what the spec's §11 "normalized list of usable compute targets" refers to; on
your host it is legitimately **empty**, and the code says so loudly rather than
inventing entries.

One honest caveat is baked in: the spec wants targets *"in measured-preference
order,"* but measurement is Phase 2's job. So Phase 1 emits a **provisional**
heuristic order (CPU first as the bandwidth-friendly decode default, then iGPU,
then NPU — following the routing intuition of §15) and every target's
`preference_rank` is explicitly labelled *"provisional; finalized by
Calibration."* We never present a guess as a measurement.

### 5.2 Provisional Capability Class (`classify.py`)

The class is a **deterministic function of the profile** (§11 invariant): the
host is placed in the highest class whose core-count and RAM minimums are both
met, per the §5 envelope table. Below the C0 floor it returns a distinct
`below-minimum` label naming the unmet requirement (because the full system must
refuse to start there, §5). The rationale string also explains what keeps the
host from the next class up.

Your machine → **C0**: 6 physical cores and 14.4 GiB RAM clear the C0 envelope
but fall short of C1's 8-core / 16 GB bar. A small RAM tolerance is applied
(a nominal 16 GB machine reports ~14.6 GiB usable after firmware/iGPU carve-out),
but the 6-core count keeps it at C0 regardless — honest, not flattering.

### 5.3 The orchestrator (`profiler.py`)

`profile_host()` runs every detector, then performs the **usable upgrade** in one
place: it promotes ISA features, the iGPU, and the NPU from present to usable
*iff* the backend inventory supports it. Concentrating that decision in a single
function is what makes the honesty rules auditable — there is exactly one line of
reasoning to check. It then assembles warnings and returns the frozen
`CapabilityProfile`.

---

## 6. How this satisfies the Phase-1 acceptance bar

| Acceptance clause (§32/§33) | Where it's met |
|---|---|
| Verifiable Capability Profile on the target machine | `models.py` (frozen, JSON-serializable) + a green smoke test |
| Working memory-bandwidth probe | `bandwidth.py` — measured `~24 GiB/s` on your host |
| Correct present-but-unusable reporting | ISA rule + accelerator rule applied in `profiler.py`; verified by `test_usability_requires_a_backend` |
| Profile is immutable (§11) | `@dataclass(frozen=True)` + tuples; verified by `test_profile_is_frozen` |
| Classification deterministic & a function of the profile | `classify.py`; verified by `test_classification_is_deterministic` |
| No network I/O (§33.1) | Detection touches only local files/commands; no sockets are opened anywhere |
| No hard-coded absolute memory budget (§33.2) | Phase 1 defines **no** budgets; it only *reports* totals. Budgeting is Phase 3, and even the bandwidth probe sizes buffers as a fraction of *available* RAM |

The smoke test (`tests/test_profiler_smoke.py`) encodes the contract-level
invariants so regressions in later phases are caught immediately.

---

## 7. Deliberate limitations (and who fixes them)

These are **intentional scope boundaries**, not omissions:

- **Preference order is heuristic, not measured.** By design — measurement is
  **Phase 2 (Calibration)**. Phase 1 labels it provisional.
- **Capability Class is provisional.** Finalized by combining with the
  Calibration Record — **Phase 2**.
- **The bandwidth probe is single-threaded and conservative.** It's a floor.
  Real per-workload throughput (per compute target, at thermal steady state) is
  **Phase 2's** sustained-load probe.
- **Full detail on macOS/Windows.** Linux is fully enumerated; other OSes report
  conservatively rather than guess. Extending them is future work behind the same
  data model — no contract change required.
- **Driver-reported iGPU allocation limits** are only partially surfaced (the AMD
  VRAM carve-out). The true constraint is the Unified Memory Budget, which is the
  **Resource Manager's (Phase 3)** responsibility.

Each limitation is discharged by a specific later phase that consumes this exact
profile — which is the whole point of building bottom-up.
