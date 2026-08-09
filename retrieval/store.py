"""On-disk index store layout (Architecture §23).

One directory per corpus under the local, gitignored data home. Holds the dense
vectors (memory-mapped), the BM25 index, the chunk metadata (aligned row-for-row
with the vectors), the fingerprints for incremental maintenance, and the index
stamp the Compatibility Guard checks.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from runtime import paths as _paths

from .models import Chunk, IndexStamp


def index_root() -> Path:
    """Absolute index root. Resolved per call so ARIA_HOME is always honoured
    and a process launched from another directory still finds its indices."""
    return _paths.index_dir()
_META = "chunks.jsonl"
_FINGERPRINTS = "fingerprints.json"
_FILESTAT = "filestat.json"
_STAMP = "stamp.json"

# An index name is a single directory component under the index root, never a path.
# Without this, a name like "../../x" would place (and later delete) index files
# anywhere on disk — the name reaches the store straight from the CLI.
_VALID_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


class InvalidIndexNameError(ValueError):
    """Raised when an index name is not a single, safe directory component."""


def validate_index_name(name: str) -> str:
    """Return `name` if it is a safe single path component, else raise."""
    if not _VALID_NAME.match(name or "") or name in (".", ".."):
        raise InvalidIndexNameError(
            f"Invalid index name {name!r}. Use letters, digits, dot, dash or "
            "underscore only — an index name is a directory name, not a path.")
    return name


class IndexStore:
    def __init__(self, name: str = "default"):
        self.dir = index_root() / validate_index_name(name)

    def exists(self) -> bool:
        return (self.dir / _STAMP).exists()

    # -------------------------------------------------------------- chunks
    def write_chunks(self, chunks: list[Chunk]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / _META).open("w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c.to_dict()) + "\n")

    def read_chunks(self) -> list[Chunk]:
        path = self.dir / _META
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as fh:
            return [Chunk.from_dict(json.loads(line)) for line in fh if line.strip()]

    def count_chunks(self) -> int:
        """How many chunks are indexed, without parsing any of them.

        A no-op refresh still wants to report the index size, and deserializing
        17 500 JSON records to count them takes seconds.
        """
        path = self.dir / _META
        if not path.exists():
            return 0
        with path.open("rb") as fh:
            return sum(1 for line in fh if line.strip())

    # -------------------------------------------------------- fingerprints
    def write_fingerprints(self, fp: dict[str, str]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / _FINGERPRINTS).write_text(json.dumps(fp, indent=0), encoding="utf-8")

    def read_fingerprints(self) -> dict[str, str]:
        path = self.dir / _FINGERPRINTS
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    # ---------------------------------------------------------- file states
    # `mtime_ns:size` per indexed path. Distinct from the fingerprints above:
    # those answer "is re-embedding needed?" exactly, this answers "might this
    # have changed?" in microseconds. See retrieval.freshness.
    def write_file_states(self, states: dict[str, str]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / _FILESTAT).write_text(json.dumps(states, indent=0), encoding="utf-8")

    def read_file_states(self) -> dict[str, str]:
        path = self.dir / _FILESTAT
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    # --------------------------------------------------------------- stamp
    def write_stamp(self, stamp: IndexStamp) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / _STAMP).write_text(json.dumps(stamp.to_dict(), indent=2), encoding="utf-8")

    def read_stamp(self) -> IndexStamp | None:
        path = self.dir / _STAMP
        if not path.exists():
            return None
        return IndexStamp.from_dict(json.loads(path.read_text(encoding="utf-8")))
