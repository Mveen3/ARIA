"""Prefix-KV Cache.

The prompt is structured as a stable prefix (system instructions, tool schema,
retrieved-context block) followed by a volatile suffix (the conversation turn).
Re-prefilling that large stable block on every reason–act step is the dominant
per-step latency on the target hardware — so we cache the KV tensors for the
prefix, keyed by a content hash, and restore them instead of recomputing.

Implementation: the backend can snapshot/restore its full KV state
(``save_state`` / ``load_state``). After evaluating a prefix once we snapshot it;
on the next turn with the *same* prefix we restore the snapshot (a memcpy) rather
than re-running the transformer over hundreds of tokens.

Capacity is bounded by a byte budget (the Session Plan's KV budget); eviction is
LRU and is coordinated with the Memory Watchdog, which may call
:meth:`evict_all` under pressure.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


@dataclass
class _Entry:
    key: str
    n_tokens: int
    state: Any
    approx_bytes: int


class PrefixKVCache:
    def __init__(self, capacity_bytes: int):
        self._capacity = max(0, capacity_bytes)
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key_for(prefix_text: str) -> str:
        return hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()[:32]

    def get(self, key: str) -> _Entry | None:
        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)     # LRU touch
            self.hits += 1
        else:
            self.misses += 1
        return entry

    def put(self, key: str, n_tokens: int, state: Any, approx_bytes: int) -> None:
        if self._capacity == 0:
            return
        if key in self._entries:
            self._bytes -= self._entries[key].approx_bytes
            del self._entries[key]
        # Evict LRU entries until the new one fits.
        while self._entries and self._bytes + approx_bytes > self._capacity:
            _, old = self._entries.popitem(last=False)
            self._bytes -= old.approx_bytes
        if approx_bytes > self._capacity:
            return  # single entry too big for the budget; skip caching it
        self._entries[key] = _Entry(key, n_tokens, state, approx_bytes)
        self._bytes += approx_bytes

    def evict_all(self) -> None:
        """Called by the Memory Watchdog under pressure."""
        self._entries.clear()
        self._bytes = 0

    @property
    def capacity_bytes(self) -> int:
        return self._capacity

    @property
    def resident_bytes(self) -> int:
        return self._bytes

    @property
    def count(self) -> int:
        return len(self._entries)
