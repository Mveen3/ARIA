"""Benchmarking & self-tuning — measure each optional feature, keep the winners.

Speculative decoding, task adapters, HyDE, multi-hop retrieval and GPU offload
are all optional, and all governed by one rule: an extension is enabled only
when it is gated in by the Capability Class *and* measured to help on this
machine.

This package is the measurement half. It runs each extension against a baseline
**on this host**, records the delta, and writes a decision. Nothing is enabled
because it sounds good; it is enabled because it was faster here.

    from benchmark import run_tuning
    report = run_tuning()      # -> TuningReport (measured, persisted)
"""

from .models import ExtensionResult, TuningReport
from .tuner import load_decisions, run_tuning

__all__ = ["ExtensionResult", "TuningReport", "load_decisions", "run_tuning"]
