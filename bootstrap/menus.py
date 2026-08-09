"""Numbered menus — the only place setup asks the user anything.

Setup is meant to be automatic. Where a genuine choice exists (what to index,
how to trade quality against speed) the user gets a short numbered list with one
option marked recommended, and answers by typing a number. There are no flags to
learn and no free-text prompts to get wrong; pressing Enter takes the
recommendation.

When stdin is not a terminal — a script, CI, a pipe — the recommended option is
taken automatically and reported, so an unattended setup still completes.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from runtime.console import Console


@dataclass(frozen=True)
class Option:
    key: str                 # stable identifier stored in setup state
    label: str
    detail: str = ""


def choose(console: Console, question: str, options: list[Option],
           *, recommended: int = 0) -> Option:
    """Ask a numbered question and return the chosen option."""
    if not sys.stdin.isatty():
        pick = options[recommended]
        console.say(f"  {question}\n    → {pick.label} (recommended; not a terminal, "
                    "so the default was taken)")
        return pick

    console.say("")
    console.say(f"  {question}")
    for index, option in enumerate(options, 1):
        mark = "  (recommended)" if index - 1 == recommended else ""
        console.say(f"    {index}. {option.label}{mark}")
        if option.detail:
            console.say(f"       {option.detail}")

    while True:
        try:
            raw = input(f"  Choose 1-{len(options)} [{recommended + 1}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            console.say("")
            return options[recommended]
        if not raw:
            return options[recommended]
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        console.say(f"    Enter a number between 1 and {len(options)}.")


def confirm(console: Console, question: str, *, default: bool = True) -> bool:
    """A yes/no question, still answered with a number for consistency."""
    yes = Option("yes", "Yes")
    no = Option("no", "No")
    options = [yes, no] if default else [no, yes]
    return choose(console, question, options, recommended=0).key == "yes"


def ask_paths(console: Console, question: str) -> tuple[str, ...]:
    """Read one or more paths, space- or comma-separated. Empty means none."""
    if not sys.stdin.isatty():
        return ()
    try:
        raw = input(f"  {question}\n  Paths: ").strip()
    except (EOFError, KeyboardInterrupt):
        return ()
    parts = [p.strip() for p in raw.replace(",", " ").split() if p.strip()]
    return tuple(parts)
