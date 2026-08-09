"""Task steering — a system-instruction and sampling profile per turn.

The Orchestrator picks a profile from the query's intent and the shape of the
retrieved context: grounded coding, faithful document answer, machine
troubleshooting, long-form synthesis, or general. Steering is prompt- and
decoding-policy based; each profile pairs an instruction fragment with sampling
parameters, so grounded coding runs cooler (more deterministic) than open-ended
synthesis.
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

_SYSTEM = TaskProfile(
    "machine-troubleshooting",
    "The user is asking about this computer. Find out what is actually true "
    "before answering: use system_report for live state, read the relevant "
    "configuration or log file, and search the web when the answer depends on "
    "something specific to a package, driver or kernel version. Quote the output "
    "you saw. When you propose a fix, say what it changes and what it risks; "
    "prefer the smallest reversible step.",
    temperature=0.2, top_p=0.9)

_GENERAL = TaskProfile(
    "general",
    "Answer concisely and correctly.",
    temperature=0.4, top_p=0.9)

_CODE_HINT = re.compile(
    r"\b(code|function|class|bug|implement|refactor|test|script|"
    r"stack ?trace|compile|def |import )\b|[A-Za-z0-9_]+\(", re.IGNORECASE)
_SYSTEM_HINT = re.compile(
    r"\b(my (laptop|machine|pc|computer|system)|this (laptop|machine|pc|computer)|"
    r"cpu|gpu|ram|memory|disk|ssd|partition|driver|kernel|boot|bios|uefi|grub|"
    r"wifi|wi-?fi|bluetooth|network|dns|battery|charging|fan|overheat|throttl|"
    r"temperature|systemd|service|daemon|journalctl|dmesg|apt|dpkg|snap|flatpak|"
    r"package|install(ed)?|update|upgrade|crash(ed|ing)?|freeze|freezing|slow|"
    r"not working|won'?t (start|boot|connect)|permission denied|mount|udev|"
    r"nvidia|amdgpu|pulseaudio|pipewire|audio|sound|display|screen|resolution)\b",
    re.IGNORECASE)
_SYNTH_HINT = re.compile(
    r"\b(summari|explain in detail|write an? (essay|article|report)|overview|"
    r"compare|design|architecture|walk me through)\b", re.IGNORECASE)


def select_profile(query: str, *, has_retrieved_context: bool) -> TaskProfile:
    q = query.strip()
    # Machine questions come first: "why does my laptop throttle" mentions no
    # code but is answered by live system state, not by the index.
    if _SYSTEM_HINT.search(q):
        return _SYSTEM
    if _CODE_HINT.search(q):
        return _CODING
    if has_retrieved_context:
        return _DOC
    if _SYNTH_HINT.search(q) or len(q.split()) >= 24:
        return _SYNTHESIS
    return _GENERAL
