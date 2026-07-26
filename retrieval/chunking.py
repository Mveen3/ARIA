"""Chunking (Architecture §23).

"Sentence-window chunking with small overlap for prose; structure-aware chunking
(function/class units) for code. Parameters come from the Provisioning Plan and
are immutable for the life of the index."

  * Prose → accumulate whole sentences up to a target size with a small overlap,
    tracking the current Markdown heading path as the chunk's ``section``.
  * Code → split into function/class units. Python uses the ``ast`` module for
    exact boundaries; other languages fall back to a line-window so no language
    is unsupported.

Chunk sizes are expressed in the pinned ``chunk_prose_tokens`` (§13). We size by
whitespace words scaled to tokens (~0.75 words/token), a stable, dependency-free
proxy that is applied identically at index and query time.
"""

from __future__ import annotations

import ast
import re

from .extractors import ExtractedDoc
from .models import Chunk, SourceMetadata

_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+|\n|$)")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_WORDS_PER_TOKEN = 0.75
_CODE_WINDOW_LINES = 60
_CODE_WINDOW_OVERLAP = 10


def chunk_document(doc: ExtractedDoc, *, prose_tokens: int, overlap_tokens: int) -> list[Chunk]:
    if doc.kind == "code":
        segments = _chunk_code(doc)
    else:
        segments = _chunk_prose(doc, prose_tokens=prose_tokens, overlap_tokens=overlap_tokens)

    chunks: list[Chunk] = []
    for ordinal, (text, section, start, end) in enumerate(segments):
        text = text.strip()
        if not text:
            continue
        chunks.append(Chunk(
            id=f"{doc.path}#{ordinal}",
            text=text,
            source=SourceMetadata(
                path=doc.path, kind=doc.kind, language=doc.language,
                start_line=start, end_line=end, section=section),
            doc_fingerprint=doc.fingerprint,
            ordinal=ordinal,
        ))
    return chunks


# --------------------------------------------------------------------- prose
def _chunk_prose(doc: ExtractedDoc, *, prose_tokens: int, overlap_tokens: int):
    target_words = max(20, round(prose_tokens * _WORDS_PER_TOKEN))
    overlap_words = max(0, round(overlap_tokens * _WORDS_PER_TOKEN))

    lines = doc.text.splitlines()
    heading_stack: list[tuple[int, str]] = []
    # Build (sentence, section, line_no) units, tracking Markdown headings.
    units: list[tuple[str, str, int]] = []
    for i, line in enumerate(lines, start=1):
        m = _MD_HEADING.match(line)
        if m:
            level = len(m.group(1))
            heading_stack = [(lvl, t) for (lvl, t) in heading_stack if lvl < level]
            heading_stack.append((level, m.group(2).strip()))
            continue
        section = " > ".join(t for _, t in heading_stack)
        for s in _SENTENCE.findall(line):
            s = s.strip()
            if s:
                units.append((s, section, i))

    # Accumulate sentences into windows of ~target_words with word overlap.
    chunks = []
    buf: list[tuple[str, str, int]] = []
    count = 0
    for unit in units:
        buf.append(unit)
        count += len(unit[0].split())
        if count >= target_words:
            chunks.append(_emit_prose(buf))
            # Carry an overlap tail into the next window.
            tail, tail_words = [], 0
            for u in reversed(buf):
                if tail_words >= overlap_words:
                    break
                tail.insert(0, u)
                tail_words += len(u[0].split())
            buf, count = list(tail), tail_words
    if buf:
        chunks.append(_emit_prose(buf))
    return chunks


def _emit_prose(buf):
    text = " ".join(u[0] for u in buf)
    section = buf[0][1]
    return text, section, buf[0][2], buf[-1][2]


# --------------------------------------------------------------------- code
def _chunk_code(doc: ExtractedDoc):
    if doc.language == "python":
        segments = _chunk_python(doc.text)
        if segments:
            return segments
    return _chunk_by_lines(doc.text)


def _chunk_python(source: str):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    lines = source.splitlines()
    segments = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            text = "\n".join(lines[start - 1:end])
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            segments.append((text, f"{kind} {node.name}", start, end))
    if not segments:
        return []
    # Prepend any module-level preamble (imports, constants) before the first def.
    first = segments[0][2]
    if first > 1:
        preamble = "\n".join(lines[: first - 1]).strip()
        if preamble:
            segments.insert(0, (preamble, "module", 1, first - 1))
    return segments


def _chunk_by_lines(source: str):
    lines = source.splitlines()
    segments = []
    step = _CODE_WINDOW_LINES - _CODE_WINDOW_OVERLAP
    for start in range(0, len(lines), step):
        window = lines[start:start + _CODE_WINDOW_LINES]
        if not any(l.strip() for l in window):
            continue
        segments.append(("\n".join(window), "", start + 1, start + len(window)))
        if start + _CODE_WINDOW_LINES >= len(lines):
            break
    return segments
