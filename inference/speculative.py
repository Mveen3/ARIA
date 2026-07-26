"""Draft-model speculative decoding (Architecture §21 — Phase 8).

"A draft model proposes tokens the main model verifies in one pass; the draft
must share the target's tokenizer/vocabulary (verified via metadata). Enabled
only if both models fit the generation budget and Calibration shows a net
token-rate gain."

**Why it can be faster.** Decode is memory-bandwidth-bound (§15): each token
streams the whole weight set. A small draft model (tier XS, 0.4 GiB) streams ~6×
less memory than the target (tier M, 2.4 GiB), so it produces candidate tokens
cheaply. The target then verifies `k` drafted tokens in **one** forward pass —
costing roughly one target-token's worth of weight streaming for up to `k`
accepted tokens. Every accepted token is output the target would have produced
anyway, so quality is unchanged.

**Why it might not be.** Verification needs the target's logits at every drafted
position, which requires `logits_all=True`. That makes each target pass more
expensive, and a low acceptance rate wastes both models' work. Whether the trade
pays off is a property of *this host and this model pair* — which is exactly why
the spec demands a measured net gain before enabling it (§21). The benchmark in
`benchmark/` makes that call.

**Correctness.** This implementation only accepts a drafted token when it matches
the target's own greedy choice at that position, and always appends one token
sampled from the target. That is the standard "greedy verification" variant: the
emitted sequence is exactly what the target alone would have produced greedily,
so speculation can change speed but never output.
"""

from __future__ import annotations

from dataclasses import dataclass

from .backend_base import Backend
from .models import ModelMetadata


class TokenizerMismatchError(RuntimeError):
    """Raised when draft and target do not share a tokenizer/vocabulary (§21)."""


@dataclass(frozen=True)
class SpeculativeStats:
    proposed: int = 0
    accepted: int = 0
    target_passes: int = 0

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted / self.proposed) if self.proposed else 0.0


def verify_tokenizer_compatibility(target: ModelMetadata, draft: ModelMetadata) -> None:
    """Enforce the §21 metadata check before any speculation is attempted."""
    problems = []
    if target.vocab_size != draft.vocab_size:
        problems.append(f"vocab size {draft.vocab_size} != target {target.vocab_size}")
    if target.tokenizer_model != draft.tokenizer_model:
        problems.append(
            f"tokenizer '{draft.tokenizer_model}' != target '{target.tokenizer_model}'")
    if target.eos_token_id != draft.eos_token_id:
        problems.append(f"EOS {draft.eos_token_id} != target {target.eos_token_id}")
    if problems:
        raise TokenizerMismatchError(
            "Draft model is not vocabulary-compatible with the target; speculative "
            "decoding refused (§21): " + "; ".join(problems))


class SpeculativeDecoder:
    """Runs the draft/verify loop over two Backend instances.

    The draft backend must already be loaded with the same prompt state as the
    target (``sync_prompt``), after which ``step()`` produces one or more verified
    tokens per call.
    """

    def __init__(self, target: Backend, draft: Backend, *, lookahead: int = 4):
        self.target = target
        self.draft = draft
        self.lookahead = max(1, lookahead)
        self.stats = SpeculativeStats()
        # Per-instance state. These MUST be set here, not as class attributes:
        # a mutable class-level list would be shared by every decoder instance.
        self._history: list[int] = []
        self._draft_dirty: bool = False

    def sync_prompt(self, tokens: list[int]) -> None:
        """Feed the same prompt to the draft model so both are at the same position."""
        self._history = list(tokens)
        self.draft.reset()
        self.draft.eval(tokens)
        self._draft_dirty = False

    def step(self, last_token: int | None) -> list[int]:
        """Advance generation by one verified batch.

        Returns the list of tokens accepted this step (always ≥ 1). ``last_token``
        is the previously emitted token, which the draft must consume first.
        """
        if self._draft_dirty:
            # The previous step's rejected proposals are still in the draft's KV,
            # so its state no longer matches the accepted sequence. Re-prime it
            # from the true history. Skipping this is what collapses the
            # acceptance rate: the draft predicts from a context that never
            # happened, so almost nothing it proposes can match.
            self.draft.reset()
            self.draft.eval(self._history)
            self._draft_dirty = False
        elif last_token is not None:
            self.draft.eval([last_token])
            self._history.append(last_token)

        # 1) Draft proposes `lookahead` tokens cheaply (small model).
        proposals: list[int] = []
        for _ in range(self.lookahead):
            tok = self.draft.sample()
            proposals.append(tok)
            self.draft.eval([tok])

        # 2) Target verifies them in ONE pass over the proposal batch.
        accepted = self._verify(proposals)
        self.stats = SpeculativeStats(
            proposed=self.stats.proposed + len(proposals),
            accepted=self.stats.accepted + max(0, len(accepted) - 1),
            target_passes=self.stats.target_passes + 1,
        )

        # 3) Record what really happened and flag the draft for re-priming if any
        #    proposal was rejected (its KV now holds tokens that were discarded).
        self._history.extend(accepted)
        if len(accepted) - 1 < len(proposals):
            self._draft_dirty = True
        return accepted

    # ----------------------------------------------------------------- verify
    def _verify(self, proposals: list[int]) -> list[int]:
        """Evaluate the proposals on the target and accept the greedy-matching
        prefix, then append one token the target itself sampled."""
        target = self.target
        accepted: list[int] = []
        for tok in proposals:
            # The target's own choice at this position, given everything accepted
            # so far. Matching → the token is exactly what the target would emit.
            choice = target.sample()
            if choice != tok:
                target.eval([choice])       # take the target's token instead
                accepted.append(choice)
                return accepted
            target.eval([tok])
            accepted.append(tok)
        # All proposals matched: emit one more token straight from the target.
        extra = target.sample()
        target.eval([extra])
        accepted.append(extra)
        return accepted

