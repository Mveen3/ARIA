"""Model-tier table (Architecture §15).

The representative, configurable tier table the spec gives for generation-model
selection. Calibration uses it to answer two questions per tier: *would it fit
the generation budget?* and *what decode/prefill throughput would it get on this
host?* (via the roofline estimator).

Sizes are approximate and quantized (the format ARIA actually runs, §19). The
``quantized_gib`` doubles as the roofline's "bytes read per decoded token",
because decode is memory-bound: each new token requires streaming the whole
weight set once (§15, decode routing rationale).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelTier:
    name: str
    params_b: float          # billions of parameters (approx)
    quantized_gib: float     # on-disk / in-RAM quantized weight size (approx, GiB)


# The §15 representative table. Ordered small -> large.
TIER_TABLE: tuple[ModelTier, ...] = (
    ModelTier("XS", 0.5, 0.4),
    ModelTier("S", 1.5, 1.1),
    ModelTier("M", 3.5, 2.4),
    ModelTier("L", 7.5, 4.7),
    ModelTier("XL", 13.5, 8.5),
)
