"""Calibration Subsystem — how fast this machine really is.

After the Hardware Profiler establishes *what* the host is, Calibration measures
*how fast* it actually is — and, crucially, how fast it stays under sustained
load once it heats up. It emits an immutable Calibration Record and, combined
with the Capability Profile, **finalizes** the Capability Class the Profiler
could only mark provisional.

Calibration runs before any model is loaded, so it cannot time a real one. It
*measures* the host's fundamental limits (sustained memory bandwidth, compute
throughput, and the sustained-vs-peak thermal ratio) and *estimates* per-tier
decode/prefill throughput from a roofline model. Every estimate is labelled as
such; once the chosen model is loaded, re-calibration replaces the estimates
with real measurements behind this same record.

Public entry points:

    from calibration import calibrate_host
    record = calibrate_host()          # -> CalibrationRecord (frozen)

    from calibration import CalibrationRecord
"""

from .calibrator import calibrate_host
from .models import CalibrationRecord

__all__ = ["CalibrationRecord", "calibrate_host"]
