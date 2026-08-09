"""Device selection — put the model on the fastest thing the machine has.

The old routing had one accelerator concept, "the iGPU", and it was opt-in: the
plan only offloaded layers if a benchmark had previously voted for it, and it
pinned ``main_gpu=0`` on the assumption that index 0 is the integrated GPU. On a
laptop with a discrete GPU that is wrong twice over — the discrete card is
ignored by default, and the index it is pinned to means whatever llama.cpp's
internal device filtering decided that day.

This module replaces both assumptions:

  * **Preference order is discrete → integrated → CPU**, and it is the *default*,
    not something the user has to earn by running a tuner. A GPU that exists and
    can hold the model gets used.
  * **Selection is by pinning, not by index.** The chosen device is made the only
    one its backend can see (see :meth:`Accelerator.env`), so "device 0" is
    unambiguous no matter how the backend orders or filters its list.
  * **How much fits is arithmetic against installed capacity.** Offload is full
    when weights + KV + scratch + encoders fit, and a computed partial otherwise.

That last point was learned the hard way. Sizing against *free* VRAM and then
loading the embedder and cross-encoder onto the same card produced a session
that asked a 4 GiB GPU for 3.3 GiB with a bare desktop — fine at setup, and over
the line the moment a browser opened. Vulkan does not refuse when it runs out;
it spills to host memory, where decode drops tenfold (prefill stays fast, which
is what makes the symptom so confusing) and system RAM disappears. So
:func:`plan_placement` decides device, context length and encoder placement
together, against installed capacity minus a fixed reserve for the desktop.

Nothing here is trusted blindly: setup measures decode on the selected device and
against the CPU, and records the result. Policy proposes; measurement disposes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from profiler.accelerator import Accelerator, AcceleratorSurvey

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

# VRAM left for everything that is not ARIA. Sized from the card's *installed*
# capacity rather than from whatever happens to be free at the moment of
# planning, because installed VRAM is a constant and free VRAM is a reading
# taken while the user happened to have a browser open. Planning against the
# reading produces a configuration that fits at setup time and overflows an hour
# later — and Vulkan does not fail when it overflows, it silently spills to host
# memory, where decode drops by an order of magnitude and system RAM disappears.
_DESKTOP_VRAM_RESERVE_FRAC = 0.20
_DESKTOP_VRAM_RESERVE_MIN = 768 * MIB

# Scratch buffers llama.cpp allocates on the device beyond weights and KV
# (compute graph, logits, batch staging). Scales mildly with context.
_SCRATCH_BASE_BYTES = 320 * MIB
_SCRATCH_PER_1K_CTX = 24 * MIB

# What the encoders cost on the device: bge-small is 61 MiB resident and the
# cross-encoder 209 MiB, both measured, plus their own compute buffers.
ENCODER_VRAM_BYTES = 400 * MIB

# A context this short is not worth putting on the device at all.
_MIN_DEVICE_CONTEXT = 2048

# Ceiling on the context when the model is split across GPU and CPU: prefill
# over the CPU-resident layers is what the user waits on, and it grows with the
# window.
_MAX_SPLIT_CONTEXT = 8192

# Below this share of layers a discrete GPU stops being the better bet: the
# CPU-resident remainder dominates decode and every token pays a PCIe round trip.
_MIN_USEFUL_LAYER_FRACTION = 0.35

ALL_LAYERS = 999


def usable_vram(device: Accelerator) -> int:
    """VRAM ARIA may plan against on ``device``.

    For a discrete card this is installed capacity minus a reserve for the
    desktop. For an integrated GPU it is meaningless as a separate pool — the
    memory is system RAM, and the RAM budget already governs it.
    """
    if device.unified_memory:
        return device.total_bytes
    reserve = max(_DESKTOP_VRAM_RESERVE_MIN,
                  int(device.total_bytes * _DESKTOP_VRAM_RESERVE_FRAC))
    return max(0, device.total_bytes - reserve)


def scratch_bytes(context_length: int) -> int:
    return _SCRATCH_BASE_BYTES + int(_SCRATCH_PER_1K_CTX * max(1, context_length / 1024))


def layers_that_fit(
    device: Accelerator,
    *,
    weights_bytes: int,
    kv_bytes: int,
    n_layers: int,
    context_length: int,
    encoder_bytes: int = 0,
) -> int:
    """How many transformer layers fit on ``device`` — ``ALL_LAYERS`` if all do.

    A unified-memory device (an iGPU) is charged against the same DRAM the CPU
    path would use, so "fitting" there is a question for the memory budget, not
    for VRAM: partial offload buys nothing and only splits the graph. Discrete
    VRAM is a real, separate ceiling, so it gets real arithmetic — including the
    encoders, which share the card and were previously not counted at all.
    """
    if n_layers <= 0:
        return ALL_LAYERS
    if device.unified_memory:
        return ALL_LAYERS

    usable = usable_vram(device) - scratch_bytes(context_length) - encoder_bytes
    if usable <= 0:
        return 0
    if weights_bytes + kv_bytes <= usable:
        return ALL_LAYERS

    # Partial: KV lives on the device for the layers that are on the device, so
    # charge both per layer and solve for the layer count that fits.
    per_layer = (weights_bytes + kv_bytes) / n_layers
    return max(0, min(n_layers, int(usable // per_layer)))


@dataclass(frozen=True)
class Placement:
    """Where generation runs, how long its context may be, and where encoders go.

    These three answers cannot be made independently on a card with a few
    gigabytes of VRAM. Choosing a context length from *system* RAM and then
    loading two encoders onto the device is how a 4 GiB card ends up asked for
    3.3 GiB by ARIA alone: it fits on a bare desktop and overflows the moment a
    browser opens. So one function decides all three against one budget.
    """

    device: Accelerator | None
    gpu_layers: int
    full_offload: bool
    context_length: int
    kv_budget_bytes: int
    encoders_on_device: bool
    reason: str
    rejected: tuple[tuple[str, str], ...] = ()

    @property
    def kind(self) -> str:
        return self.device.kind if self.device else "cpu"

    @property
    def label(self) -> str:
        if self.device is None:
            return "CPU"
        suffix = "" if self.full_offload else f" ({self.gpu_layers} layers)"
        return f"{self.device.description}{suffix}"

    def env(self) -> dict[str, str]:
        return self.device.env() if self.device else {}


def plan_placement(
    survey: AcceleratorSurvey,
    *,
    weights_bytes: int,
    n_layers: int,
    kv_bytes_per_token: int,
    allowed_contexts: tuple[int, ...],
    ram_kv_budget_bytes: int,
    encoder_bytes: int = ENCODER_VRAM_BYTES,
) -> Placement:
    """Resolve device, context length and encoder placement against one budget."""
    contexts = sorted(allowed_contexts) or [_MIN_DEVICE_CONTEXT]

    def context_for(kv_budget: int) -> tuple[int, int]:
        """Largest allowed context whose KV fits ``kv_budget``, and that KV size."""
        fitting = [c for c in contexts
                   if kv_bytes_per_token * c <= kv_budget] or [contexts[0]]
        chosen = max(fitting)
        return chosen, kv_bytes_per_token * chosen

    if not survey.backend_supports_offload:
        context, _ = context_for(ram_kv_budget_bytes)
        return Placement(
            None, 0, False, context, ram_kv_budget_bytes, False,
            "The installed llama.cpp build has no GPU path compiled in, so every "
            "layer runs on the CPU. Installing a Vulkan or CUDA build would let "
            "ARIA use this machine's GPU.")

    rejected: list[tuple[str, str]] = []
    order = {"discrete": 0, "integrated": 1}
    candidates = sorted(survey.gpus, key=lambda d: (order.get(d.kind, 9), -d.total_bytes))

    for device in candidates:
        if device.unified_memory:
            # Shared memory: the RAM budget already governs this, and offloading
            # everything is free because the weights sit in the same DRAM either
            # way. Encoders likewise cost nothing extra to place here.
            context, _ = context_for(ram_kv_budget_bytes)
            return Placement(
                device, ALL_LAYERS, True, context, ram_kv_budget_bytes, True,
                f"{device.description} shares system RAM; running generation and "
                "the encoders there, sized by the RAM budget.", tuple(rejected))

        usable = usable_vram(device)
        # Try to keep the encoders on the device, trading context length for it.
        #
        # Scratch is charged for the context actually under consideration, not
        # for the largest one the config allows. Charging the maximum was a
        # quiet disaster: it reserved a gigabyte for a 32k window nobody was
        # going to use, concluded the encoders would not fit, and exiled the
        # cross-encoder to the CPU — where reranking one query took **5.1
        # seconds** instead of a fraction of one, on every single question.
        best: Placement | None = None
        for encoders_here in (True, False):
            reserved = encoder_bytes if encoders_here else 0
            for context in sorted(contexts, reverse=True):
                needed = (weights_bytes + kv_bytes_per_token * context
                          + scratch_bytes(context) + reserved)
                if needed > usable:
                    continue
                kv_budget = kv_bytes_per_token * context
                if ram_kv_budget_bytes:
                    kv_budget = min(kv_budget, ram_kv_budget_bytes)
                    if kv_bytes_per_token * context > ram_kv_budget_bytes:
                        continue
                note = (
                    f"Model, KV cache and encoders all fit in {device.description} "
                    f"({usable / GIB:.1f} GiB usable of "
                    f"{device.total_bytes / GIB:.1f} GiB installed)."
                    if encoders_here else
                    f"Model and KV cache fit in {device.description} "
                    f"({usable / GIB:.1f} GiB usable); the encoders run on the CPU "
                    "so they cannot crowd out generation.")
                best = Placement(device, ALL_LAYERS, True, context, kv_budget,
                                 encoders_here, note, tuple(rejected))
                break
            if best is not None:
                break
        if best is not None and best.context_length >= _MIN_DEVICE_CONTEXT:
            return best

        # Weights alone do not fit: offload what does, run the rest on the CPU.
        # Cap the context while split, because prefill over the CPU-resident
        # layers is what the user waits on and it grows with the window; a
        # 32k context on a half-offloaded 7B model is minutes to first token.
        split_contexts = [c for c in contexts if c <= _MAX_SPLIT_CONTEXT] or [contexts[0]]
        context = max(c for c in split_contexts
                      if kv_bytes_per_token * c <= ram_kv_budget_bytes
                      or c == split_contexts[0])
        kv_bytes = kv_bytes_per_token * context
        fits = layers_that_fit(device, weights_bytes=weights_bytes, kv_bytes=kv_bytes,
                               n_layers=n_layers, context_length=context)
        if fits >= max(1, int(n_layers * _MIN_USEFUL_LAYER_FRACTION)):
            return Placement(
                device, fits, False, context, ram_kv_budget_bytes, False,
                f"{fits} of {n_layers} layers fit in {device.description} "
                f"({usable / GIB:.1f} GiB usable); the rest run on the CPU, and the "
                "encoders stay on the CPU too.", tuple(rejected))
        rejected.append((
            device.description,
            f"only {fits}/{n_layers} layers fit in {usable / GIB:.1f} GiB of usable "
            "VRAM — too little to help"))

    context, _ = context_for(ram_kv_budget_bytes)
    reason = ("No GPU is visible to the inference backend; running on the CPU."
              if not candidates else
              "No GPU can hold enough of the model to beat the CPU; running on the CPU.")
    return Placement(None, 0, False, context, ram_kv_budget_bytes, False, reason,
                     tuple(rejected))


# --------------------------------------------------------------------------- #
# Applying the choice                                                         #
# --------------------------------------------------------------------------- #
def apply_device_env(env: dict[str, str]) -> None:
    """Pin the backend to the chosen device.

    Must run **before** llama.cpp is imported anywhere in the process: ggml fixes
    its device list when the shared library loads, and a later change to the
    environment has no effect at all.
    """
    for key in ("GGML_VK_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        os.environ.pop(key, None)
    os.environ.update(env)


def llama_is_loaded() -> bool:
    """True once llama.cpp is imported — after this, pinning no longer applies."""
    import sys

    return "llama_cpp" in sys.modules


def placement_from_state(state) -> Placement | None:
    """Rebuild the placement setup recorded, without re-probing the machine.

    Enumerating devices costs a subprocess and a backend init (a couple of
    seconds). Startup does it exactly zero times: setup already chose, measured
    and wrote down the answer.
    """
    if state is None or not getattr(state, "device", None):
        return None
    choice = state.device
    context = getattr(state, "context_length", 0) or 0
    if choice.kind == "cpu" or not choice.name or choice.name == "CPU":
        return Placement(None, 0, False, context, 0, False,
                         choice.note or "Setup selected the CPU path.")
    device = Accelerator(
        backend=choice.backend.capitalize() if choice.backend.islower() else choice.backend,
        device_index=choice.device_index or 0,
        name=choice.name,
        description=choice.name,
        kind=choice.kind,
        total_bytes=choice.vram_total_bytes,
        free_bytes=choice.vram_free_bytes,
        unified_memory=(choice.kind != "discrete"),
    )
    return Placement(
        device,
        choice.gpu_layers,
        choice.gpu_layers >= ALL_LAYERS,
        context,
        getattr(choice, "kv_budget_bytes", 0) or 0,
        bool(getattr(choice, "encoders_on_device", False)),
        choice.note or f"Setup selected {choice.name}.",
    )


def preferred_device(state=None, survey: AcceleratorSurvey | None = None):
    """The device generation would run on, without needing to know the model.

    Tier selection needs this: which model to run depends on what the device can
    hold, and what the device can hold does not depend on the model. Resolving
    the two in that order is what stops a 7B model being chosen for a 4 GiB card
    on the strength of a CPU-derived estimate.
    """
    recorded = placement_from_state(state)
    if recorded is not None:
        return recorded.device
    if survey is None:
        return None
    if not survey.backend_supports_offload:
        return None
    order = {"discrete": 0, "integrated": 1}
    candidates = sorted(survey.gpus, key=lambda d: (order.get(d.kind, 9), -d.total_bytes))
    return candidates[0] if candidates else None


def generation_capacity_bytes(device, *, encoder_bytes: int = ENCODER_VRAM_BYTES) -> int:
    """Weight budget on ``device``: usable VRAM less scratch, encoders and a
    minimum KV cache. Zero means "no device ceiling" (CPU or shared memory)."""
    if device is None or device.unified_memory:
        return 0
    reserve = scratch_bytes(4096) + encoder_bytes
    return max(0, usable_vram(device) - reserve)


def resolve_placement(
    *,
    weights_bytes: int,
    n_layers: int,
    kv_bytes_per_token: int,
    allowed_contexts: tuple[int, ...],
    ram_kv_budget_bytes: int,
    state=None,
    survey: AcceleratorSurvey | None = None,
) -> Placement:
    """The placement to run with: what setup recorded, or a fresh survey if it must."""
    recorded = placement_from_state(state)
    if recorded is not None:
        return recorded
    if survey is None:
        from profiler.accelerator import survey_accelerators

        survey = survey_accelerators()
    return plan_placement(
        survey, weights_bytes=weights_bytes, n_layers=n_layers,
        kv_bytes_per_token=kv_bytes_per_token, allowed_contexts=allowed_contexts,
        ram_kv_budget_bytes=ram_kv_budget_bytes)
