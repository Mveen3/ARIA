"""Accelerator Scheduler (Architecture §15).

"A single arbiter serializes or time-slices concurrent access to any shared
compute target so that, for example, encoder work and generation decode do not
thrash the same iGPU simultaneously. Components request target time through the
scheduler; the scheduler enforces the routing decisions of the Session Plan and
prevents unbounded contention."

Integrated accelerators share one memory bus, so running two heavy jobs on the
same target at once is counter-productive. This scheduler gives each *shared*
compute target a mutex: components acquire the target before using it and release
it after. The CPU is treated as non-exclusive (the OS scheduler already
multiplexes it); the iGPU/NPU are exclusive shared targets.

Phase-3 status: only the CPU target is usable today (no backend), so there is
little to arbitrate yet — but the arbiter and its contract are in place, ready for
the components (Phase 4+) that will request iGPU/NPU time through it.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager


class AcceleratorScheduler:
    """Serializes access to shared (exclusive) compute targets."""

    # Targets that must not run concurrent heavy jobs (shared memory bus).
    _EXCLUSIVE_KINDS = {"igpu", "npu"}

    def __init__(self) -> None:
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock_for(self, target: str) -> threading.Lock:
        with self._guard:
            if target not in self._locks:
                self._locks[target] = threading.Lock()
            return self._locks[target]

    @staticmethod
    def _is_exclusive(target_kind: str) -> bool:
        return target_kind in AcceleratorScheduler._EXCLUSIVE_KINDS

    @contextmanager
    def request(self, target: str, target_kind: str, *, timeout: float | None = None):
        """Acquire a shared target for the duration of a ``with`` block.

        The CPU is non-exclusive and acquired trivially. iGPU/NPU are serialized
        so two components cannot thrash the same accelerator at once.

        Yields True if access was granted, False if it timed out.
        """
        if not self._is_exclusive(target_kind):
            yield True
            return

        lock = self._lock_for(target)
        acquired = lock.acquire(timeout=timeout if timeout is not None else -1)
        try:
            yield acquired
        finally:
            if acquired:
                lock.release()
