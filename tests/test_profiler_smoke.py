"""Phase 1 smoke tests — verify the Capability Profile contract & invariants.

These assert the acceptance-relevant properties of the Profiler (Architecture
§11, §33) without depending on any particular hardware, so they pass on CI and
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
    label_a, _ = classify(p.cpu, p.memory)
    label_b, _ = classify(p.cpu, p.memory)
    assert label_a == label_b
    assert label_a in {"below-minimum", "C0", "C1", "C2", "C3"}
    assert label_a == p.provisional_capability_class


def test_usability_requires_a_backend():
    """No ISA feature or compute target may be 'usable' unless a backend exists."""
    p = _profile()
    any_backend = any(b.installed for b in p.backends)
    if not any_backend:
        assert all(not f.usable for f in p.cpu.isa_features)
        assert all(not t.usable for t in p.detected_compute_targets)
        assert p.usable_compute_targets == ()


def test_discrete_gpu_is_out_of_scope():
    p = _profile()
    for g in p.other_gpus:
        if g.kind == "discrete":
            assert g.in_scope is False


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
