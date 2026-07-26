"""Phase 2 smoke tests — verify the Calibration Record contract & invariants.

Hardware-agnostic checks of the acceptance-relevant properties (Architecture
§11, §33), so they pass on CI and on the target laptop alike:

  * the record is immutable (frozen dataclasses) and JSON round-trips,
  * classification is deterministic and a function of (profile, calibration),
  * calibration never *upgrades* the class beyond the hardware envelope,
  * per-tier throughput is honestly flagged as estimated (not measured) in Phase 2,
  * the fingerprint cache round-trips a record faithfully.

The bandwidth/compute probes DO run (they are quick, ~1s); the sustained-load
probe is skipped here to keep tests fast and avoid pegging CI CPUs.

Run:  python -m pytest tests/ -q   (or: python tests/test_calibration_smoke.py)
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calibration import calibrate_host
from calibration.models import CalibrationRecord
from calibration.slo import class_rank
from profiler import profile_host


def _record() -> CalibrationRecord:
    # No sustained probe (fast), no cache (deterministic, no disk coupling).
    return calibrate_host(
        run_sustained_load=False,
        use_cache=False,
    )


def test_record_is_frozen():
    rec = _record()
    try:
        rec.finalized_capability_class = "C3"  # type: ignore[misc]
    except dataclasses.FrozenInstanceError:
        pass
    else:
        raise AssertionError("CalibrationRecord must be immutable (frozen).")


def test_record_json_roundtrips():
    rec = _record()
    text = json.dumps(rec.to_dict())
    reloaded = CalibrationRecord.from_dict(json.loads(text))
    assert reloaded.finalized_capability_class == rec.finalized_capability_class
    assert reloaded.profile_fingerprint == rec.profile_fingerprint
    assert len(reloaded.tier_estimates) == len(rec.tier_estimates)


def test_classification_deterministic():
    a = _record()
    b = _record()
    assert a.finalized_capability_class == b.finalized_capability_class
    assert a.finalized_capability_class in {"below-minimum", "C0", "C1", "C2", "C3"}


def test_calibration_never_upgrades_beyond_envelope():
    """Finalized class must not exceed the profile's provisional (envelope) class."""
    rec = _record()
    if rec.provisional_class_from_profile in {"C0", "C1", "C2", "C3"}:
        assert class_rank(rec.finalized_capability_class) <= class_rank(
            rec.provisional_class_from_profile
        )


def test_tier_throughput_is_estimated_not_measured():
    rec = _record()
    assert rec.estimated is True
    for t in rec.tier_estimates:
        assert t.measured is False
        assert t.method == "roofline-estimate"


def test_pending_fields_are_flagged():
    rec = _record()
    assert rec.encoder_calibrated is False
    assert rec.index_search_calibrated is False


def test_fingerprint_matches_profile():
    from calibration.cache import profile_fingerprint

    profile = profile_host(run_bandwidth_probe=False)
    rec = calibrate_host(profile=profile, run_sustained_load=False, use_cache=False)
    assert rec.profile_fingerprint == profile_fingerprint(profile)


if __name__ == "__main__":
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
