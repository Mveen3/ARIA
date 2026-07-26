"""Resource Manager (Architecture §12–§17, Build Order Phase 3).

Converts ground truth — the Capability Profile (Phase 1) and Calibration Record
(Phase 2) — plus policy configuration into two concrete plans:

  * the **Provisioning Plan** (pinned, persisted, versioned): decisions that
    determine the meaning of on-disk artifacts (embedding model, chunking,
    tokenizer, index schema). Changed only by an explicit re-provision.
  * the **Session Plan** (floating, resolved each startup): generation tier,
    context length, thread count, device routing, iGPU offload, feature gates,
    and the resolved *absolute* per-component memory budgets.

It also owns graceful degradation (§16), the runtime memory watchdog (§17), and
the accelerator scheduler (§15). Every memory decision is a fraction of a
detected total resolved into an absolute value here; downstream components
consume resolved values and never re-derive them (§12).

Public entry points:

    from resource_manager import plan_session, plan_provisioning
    session = plan_session()            # -> SessionPlan (frozen)
    prov = plan_provisioning()          # -> ProvisioningPlan (frozen, pinned)
"""

from .models import ProvisioningPlan, SessionPlan
from .planner import plan_provisioning, plan_session

__all__ = ["ProvisioningPlan", "SessionPlan", "plan_provisioning", "plan_session"]
