"""Task steering (Architecture §25).

"The Orchestrator selects a task profile per turn from query intent and retrieved-
context shape (grounded coding, faithful document answer, long-form synthesis,
general). Steering is achieved through system-instruction and decoding-policy
selection by default." On classes without task adapters (C0 here) prompt-based
steering alone applies (§21).

Each profile picks a system-instruction fragment and sampling parameters — e.g.
grounded coding runs cooler (more deterministic) than long-form synthesis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TaskProfile:
    name: str
    instruction: str
    temperature: float
    top_p: float


_CODING = TaskProfile(
    "grounded-coding",
    "You are precise and cite file paths and line numbers when you reference code. "
    "Prefer correct, minimal solutions. When you run code, check the output before "
    "concluding.",
    temperature=0.2, top_p=0.9)

_DOC = TaskProfile(
    "faithful-document-answer",
    "Ground factual claims about the user's files in the retrieved context and "
    "cite the source path. Do not invent file contents. The conversation so far is "
    "also a valid source — if the user is asking about something they said "
    "earlier, answer from that. Say the answer is unavailable only when neither "
    "the context nor the conversation contains it.",
    temperature=0.3, top_p=0.9)

_SYNTHESIS = TaskProfile(
    "long-form-synthesis",
    "Produce a well-structured, thorough synthesis. Organize the answer clearly.",
    temperature=0.5, top_p=0.95)

_GENERAL = TaskProfile(
    "general",
    "Answer concisely and correctly.",
    temperature=0.4, top_p=0.9)

_CODE_HINT = re.compile(
    r"\b(code|function|class|bug|error|implement|refactor|test|run|script|"
    r"stack ?trace|compile|def |import )\b|[A-Za-z0-9_]+\(|\.\w{1,4}\b", re.I)
_SYNTH_HINT = re.compile(
    r"\b(summari|explain in detail|write an? (essay|article|report)|overview|"
    r"compare|design|architecture|walk me through)\b", re.I)


def select_profile(query: str, *, has_retrieved_context: bool) -> TaskProfile:
    q = query.strip()
    if _CODE_HINT.search(q):
        return _CODING
    if has_retrieved_context:
        return _DOC
    if _SYNTH_HINT.search(q) or len(q.split()) >= 24:
        return _SYNTHESIS
    return _GENERAL
