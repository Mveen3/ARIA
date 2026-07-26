"""Format-appropriate text extraction (Architecture §23).

"Extract text with format-appropriate extractors (code files retain language and
structural metadata)." Phase 5 supports prose (text, Markdown, PDF) and code
(by extension). Each extractor returns normalized text plus the kind/language the
chunker needs; nothing is ingested that the user did not point at (§23 consent).

New formats are a sanctioned extension point (§32): add an extractor here behind
the same ``ExtractedDoc`` contract.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

# Code extensions → language label (retained as structural metadata, §23).
CODE_LANGUAGES: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".rs": "rust", ".go": "go", ".java": "java", ".kt": "kotlin",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
    ".rb": "ruby", ".php": "php", ".swift": "swift", ".scala": "scala",
    ".sh": "shell", ".bash": "shell", ".sql": "sql", ".lua": "lua",
    ".toml": "toml", ".yaml": "yaml", ".yml": "yaml", ".json": "json",
}
PROSE_EXTENSIONS = {".md", ".markdown", ".txt", ".rst", ".text"}
PDF_EXTENSIONS = {".pdf"}

# Directories never worth indexing.
_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "data",
              ".pytest_cache", ".mypy_cache", "dist", "build", ".idea", ".vscode"}


@dataclass(frozen=True)
class ExtractedDoc:
    path: str
    kind: str            # "prose" | "code"
    language: str
    text: str
    fingerprint: str     # content hash (for incremental maintenance, §23)


def supported_extensions(*, pdf: bool = True) -> set[str]:
    exts = set(CODE_LANGUAGES) | set(PROSE_EXTENSIONS)
    if pdf:
        exts |= PDF_EXTENSIONS
    return exts


def iter_source_files(root: Path, *, pdf: bool = True):
    """Yield indexable files under ``root``, skipping noise directories."""
    allow = supported_extensions(pdf=pdf)
    root = Path(root)
    if root.is_file():
        if root.suffix.lower() in allow:
            yield root
        return
    for p in sorted(root.rglob("*")):
        if p.is_dir():
            continue
        if any(part in _SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in allow:
            yield p


def extract(path: Path) -> ExtractedDoc | None:
    """Extract one file into normalized text + metadata, or None if unreadable."""
    path = Path(path)
    ext = path.suffix.lower()
    try:
        if ext in PDF_EXTENSIONS:
            text, kind, lang = _extract_pdf(path), "prose", "pdf"
        elif ext in CODE_LANGUAGES:
            text, kind, lang = _read_text(path), "code", CODE_LANGUAGES[ext]
        elif ext in PROSE_EXTENSIONS:
            text, kind, lang = _read_text(path), "prose", ext.lstrip(".")
        else:
            return None
    except Exception:
        return None
    if not text or not text.strip():
        return None
    fingerprint = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]
    return ExtractedDoc(path=str(path), kind=kind, language=lang,
                        text=text, fingerprint=fingerprint)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _extract_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("PDF support needs 'pypdf' (conda install -c conda-forge pypdf).") from exc
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n\n".join(pages)
