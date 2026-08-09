"""Index freshness — reconciling a built index with the machine as it is now.

The index is a snapshot. Files change after it is built, and an assistant that
answers from a stale snapshot without saying so is worse than one with no index
at all: a *missing* file produces "I could not find it", which is honest, but an
*edited* file produces the previous contents quoted as fact.

Two cheap mechanisms close that gap, both built on the same recorded state:

``filestat.json`` maps each indexed path to ``mtime_ns:size``. Comparing it to a
``stat`` call costs microseconds, which makes freshness affordable in two places
where re-hashing every file would not be:

* **at startup** — the walk visits every candidate file, and only those whose
  stat differs are read and re-embedded. On a 5 500-file home directory that is
  the difference between a 3.1 s re-scan and a 0.8 s one.
* **per query** — the handful of chunks about to be shown to the model are
  checked against disk, so an excerpt from a file edited five minutes ago is
  never presented as the file's current contents.

Content hashing stays the authority during ingestion (a file can be touched
without changing, and re-embedding it is only wasted work). Here, where the
question is "might this have changed?", stat is the right instrument: it never
misses a real edit, and a false positive costs one re-read.
"""

from __future__ import annotations

import os
from pathlib import Path

# What a path's recorded state can turn out to be when checked against disk.
FRESH = "fresh"          # unchanged since it was indexed
CHANGED = "changed"      # still there, but modified
MISSING = "missing"      # deleted, renamed or moved away
UNKNOWN = "unknown"      # nothing recorded — an index built before filestat.json


def file_state(path: str | Path) -> str:
    """Recordable state of one file, or "" if it cannot be read.

    Modification time *and* size, because either alone is defeatable: an editor
    that writes in place can preserve the size, and a restore from backup can
    preserve the timestamp.
    """
    try:
        st = os.stat(path)
    except OSError:
        return ""
    return f"{st.st_mtime_ns}:{st.st_size}"


def classify(path: str, recorded: dict[str, str]) -> str:
    """Compare one indexed path against disk."""
    was = recorded.get(path)
    if not was:
        return UNKNOWN
    now = file_state(path)
    if not now:
        return MISSING
    return FRESH if now == was else CHANGED


def stale_sources(paths, recorded: dict[str, str]) -> dict[str, str]:
    """Map only the paths that are *not* fresh to why. Deduplicated.

    Several chunks usually come from the same file, so the caller passes them
    all and pays one ``stat`` per distinct path.
    """
    out: dict[str, str] = {}
    for path in dict.fromkeys(paths):
        verdict = classify(path, recorded)
        if verdict in (CHANGED, MISSING):
            out[path] = verdict
    return out


def describe(verdict: str) -> str:
    """The one-line note that replaces a stale excerpt in the model's prompt."""
    if verdict == MISSING:
        return ("This file no longer exists at this path. Do not quote the "
                "excerpt that was indexed from it.")
    return ("This file has CHANGED since it was indexed. The indexed excerpt is "
            "out of date — read the file to see what it says now.")


def current_excerpt(path: str, *, limit: int = 1200) -> str:
    """The file's text as it is right now, or "" if it cannot be read.

    When a retrieved excerpt turns out to be stale, the honest replacement is
    not a note asking the model to go and read the file — a small model given
    that instruction reliably wanders off and searches somewhere else instead of
    calling ``read_file`` on the path it was just handed. The path is known and
    the file is right there, so the excerpt is refreshed from disk directly and
    the model simply sees current text.

    Truncated, because this substitutes for one excerpt in a bounded prompt, not
    for reading the whole file — which the model can still do.
    """
    from .extractors import extract

    doc = extract(Path(path))
    if doc is None:
        return ""
    text = " ".join(doc.text.split())
    return text[:limit] + ("…" if len(text) > limit else "")
