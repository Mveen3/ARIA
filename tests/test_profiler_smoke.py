"""Profiler smoke tests — the Capability Profile contract and invariants.

These assert the Profiler's properties without depending on any particular
hardware, so they pass on CI and
on the target laptop alike:

  * the profile is immutable (frozen dataclasses),
  * it is fully JSON-serializable (the downstream contract),
  * classification is deterministic and a function of the profile,
  * honesty rules hold: nothing is 'usable' without a backend to drive it.

Run with:  python -m pytest tests/ -q      (or just: python tests/test_profiler_smoke.py)
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys

# Allow `python tests/test_profiler_smoke.py` from anywhere by putting the repo
# root on the path (pytest handles this itself; this covers the no-pytest path).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from profiler import profile_host
from profiler.classify import classify
from profiler.models import CapabilityProfile


def _profile() -> CapabilityProfile:
    # Skip the bandwidth probe to keep tests fast and deterministic.
    return profile_host(run_bandwidth_probe=False)


def test_profile_is_frozen():
    p = _profile()
    try:
        p.provisional_capability_class = "C3"  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("CapabilityProfile must be immutable (frozen).")


def test_profile_is_json_serializable():
    p = _profile()
    text = json.dumps(p.to_dict())
    reloaded = json.loads(text)
    assert reloaded["schema_version"] == p.schema_version
    assert "usable_compute_targets" in reloaded


def test_classification_is_deterministic():
    p = _profile()
    label_a, _ = classify(p.cpu, p.memory, p.all_gpus)
    label_b, _ = classify(p.cpu, p.memory, p.all_gpus)
    assert label_a == label_b
    assert label_a in {"below-minimum", "C0", "C1", "C2", "C3"}
    assert label_a == p.provisional_capability_class


def test_a_usable_gpu_raises_the_envelope():
    """The bug this guards: a laptop with a discrete GPU classified as C0 because
    it had six cores, and every optional feature was gated off as a result."""
    p = _profile()
    with_gpu, _ = classify(p.cpu, p.memory, p.all_gpus)
    without_gpu, _ = classify(p.cpu, p.memory, ())
    order = ["below-minimum", "C0", "C1", "C2", "C3"]
    assert order.index(with_gpu) >= order.index(without_gpu)
    if any(g.usable and g.kind == "discrete" for g in p.all_gpus):
        assert order.index(with_gpu) > order.index(without_gpu)


def test_usability_requires_a_backend():
    """No ISA feature or compute target may be 'usable' unless a backend exists."""
    p = _profile()
    any_backend = any(b.installed for b in p.backends)
    if not any_backend:
        assert all(not f.usable for f in p.cpu.isa_features)
        assert all(not t.usable for t in p.detected_compute_targets)
        assert p.usable_compute_targets == ()


def test_every_detected_gpu_is_in_scope():
    """A discrete GPU must be reported *and* selectable, never ignored. They are
    now the preferred generation device, so nothing may mark them out of scope."""
    p = _profile()
    for gpu in p.all_gpus:
        assert gpu.in_scope is True
    discrete = p.discrete_gpu
    if discrete is not None:
        assert discrete.kind == "discrete"


def test_device_preference_is_discrete_then_integrated_then_cpu():
    """The ordering rule, checked against synthetic devices.

    Sorting on memory size instead of kind would invert this on a real laptop:
    the integrated GPU reports 7.7 GiB of shared system RAM while the discrete
    card has 4.0 GiB of its own, and the discrete card is several times faster.
    """
    from inference.devices import preferred_device
    from profiler.accelerator import Accelerator, AcceleratorSurvey

    def dev(name, kind, gib):
        return Accelerator(name=name, description=name, backend="Vulkan",
                           device_index=0, kind=kind,
                           total_bytes=int(gib * 2**30), free_bytes=int(gib * 2**30),
                           unified_memory=(kind == "integrated"))

    igpu = dev("iGPU", "integrated", 7.7)
    dgpu = dev("dGPU", "discrete", 4.0)

    # Discrete wins even though the integrated device reports more memory.
    survey = AcceleratorSurvey(devices=(igpu, dgpu), backend_supports_offload=True)
    assert preferred_device(survey=survey).kind == "discrete"

    # Order of enumeration must not matter.
    survey = AcceleratorSurvey(devices=(dgpu, igpu), backend_supports_offload=True)
    assert preferred_device(survey=survey).kind == "discrete"

    # With no discrete card, the integrated one is used rather than the CPU.
    survey = AcceleratorSurvey(devices=(igpu,), backend_supports_offload=True)
    assert preferred_device(survey=survey).kind == "integrated"

    # Two discrete cards: the larger one.
    big = dev("big", "discrete", 12.0)
    survey = AcceleratorSurvey(devices=(dgpu, big), backend_supports_offload=True)
    assert preferred_device(survey=survey).total_bytes == big.total_bytes

    # No GPU at all, or a backend that cannot offload → CPU (None).
    assert preferred_device(survey=AcceleratorSurvey(
        devices=(), backend_supports_offload=True)) is None
    assert preferred_device(survey=AcceleratorSurvey(
        devices=(igpu, dgpu), backend_supports_offload=False)) is None


def test_usable_targets_are_subset_of_detected():
    p = _profile()
    detected_names = {t.name for t in p.detected_compute_targets}
    for t in p.usable_compute_targets:
        assert t.name in detected_names
        assert t.usable is True


if __name__ == "__main__":
    # Allow running without pytest installed.
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {fn.__name__}: {exc}")
    raise SystemExit(1 if failures else 0)


def test_optional_gpu_library_discovery_is_bounded(monkeypatch):
    from profiler import gpu

    def bounded(pattern, **options):
        assert "**" not in pattern and not options.get("recursive")
        return ["libze_loader.so.1"] if "linux-gnu/libze_loader" in pattern else []

    monkeypatch.setattr(gpu.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gpu, "find_library", lambda name: None)
    monkeypatch.setattr(gpu.glob, "glob", bounded)
    assert "Level Zero (SYCL)" in gpu._detect_compute_apis()
