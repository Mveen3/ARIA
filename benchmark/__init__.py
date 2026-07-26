"""Benchmarking & Self-Tuning (Architecture §21, §24, §32 — Build Order Phase 8).

Phase 8 adds the *optional* extensions — speculative decoding, task adapters,
HyDE, multi-hop retrieval, and additional backends — with one rule from the spec
governing all of them:

    "each gated by Capability Class and measured benefit" (§32)
    "Enabled only if ... Calibration shows a net token-rate gain" (§21)

This package is the "measured benefit" half. It runs each extension against a
baseline **on this host**, records the delta, and writes a decision. Nothing is
enabled because it sounds good; it is enabled because it was faster here.

    from benchmark import run_tuning
    report = run_tuning()      # -> TuningReport (measured, persisted)
"""

from .models import ExtensionResult, TuningReport
from .tuner import load_decisions, run_tuning

__all__ = ["ExtensionResult", "TuningReport", "run_tuning", "load_decisions"]
