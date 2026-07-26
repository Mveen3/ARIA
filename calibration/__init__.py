"""Calibration Subsystem (Architecture §10–§11, Build Order Phase 2).

After the Hardware Profiler establishes *what* the host is, Calibration measures
*how fast* it actually is — and, crucially, how fast it stays under sustained
load once it heats up. It emits an immutable Calibration Record and, combined
with the Capability Profile, **finalizes** the Capability Class that Phase 1 only
marked provisional.

Honest scope note (see docs/PHASE2_TECHNICAL.md): the inference backend does not
exist until Phase 4, so Phase 2 cannot run a real model. It therefore *measures*
the host's fundamental limits (sustained memory bandwidth, compute throughput,
and the sustained-vs-peak thermal ratio) and *estimates* per-tier decode/prefill
throughput from a roofline model. Every estimate is labelled as such, and Phase 4
re-calibration replaces estimates with real measurements behind this same record.

Public entry points:

    from calibration import calibrate_host
    record = calibrate_host()          # -> CalibrationRecord (frozen)

    from calibration import CalibrationRecord
"""

from .models import CalibrationRecord
from .calibrator import calibrate_host

__all__ = ["CalibrationRecord", "calibrate_host"]
