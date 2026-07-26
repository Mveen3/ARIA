"""Hardware Profiler (Architecture §10–§11, Build Order Phase 1).

The Profiler is the *only* component that touches OS- and vendor-specific
detection. Everything downstream consumes the immutable Capability Profile it
produces and never re-derives hardware facts.

Public entry points:

    from profiler import profile_host
    profile = profile_host()          # -> CapabilityProfile (frozen)

    from profiler import CapabilityProfile
"""

from .models import CapabilityProfile
from .profiler import profile_host

__all__ = ["CapabilityProfile", "profile_host"]
