"""Code-aware tokenization for the sparse (BM25) index (Architecture §23).

"BM25 over tokenized chunks, with tokenization that preserves technical terms,
identifiers, hyphenated tokens, and code symbols intact." A naive word-splitter
would shred ``get_user_id``, ``std::vector``, ``kebab-case`` and ``v1.2`` into
useless fragments; this tokenizer keeps them whole while ALSO emitting their
sub-parts, so a search for either the whole identifier or a part still matches.
"""

from __future__ import annotations

import re

# A "term" is a run of letters/digits with internal ._-:/ connectors kept — this
# preserves identifiers (get_user_id), namespaces (std::vector), versions (v1.2),
# paths, and hyphenated words.
_TERM = re.compile(r"[A-Za-z0-9]+(?:[._\-:/][A-Za-z0-9]+)*")
_CAMEL = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])")
_STOPWORDS = frozenset(["a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with", "from", "by", "as", "is", "are", "was", "were", "be", "been", "this", "that", "these", "those", "it", "its", "it's", "you", "your", "i", "we", "they", "he", "she", "them", "his", "her", "our"])


def _split_identifier(term: str) -> list[str]:
    """Split an identifier into its parts: snake_case, kebab, camelCase, dotted."""
    parts: list[str] = []
    for piece in re.split(r"[._\-:/]+", term):
        if not piece:
            continue
        parts.extend(m.group(0) for m in _CAMEL.finditer(piece))
    return [p for p in parts if p]


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Tokenize for BM25: lowercase terms, preserving whole identifiers AND their
    sub-parts (so both ``get_user`` and ``user`` hit)."""
    tokens: list[str] = []
    for m in _TERM.finditer(text):
        term = m.group(0)
        low = term.lower()
        tokens.append(low)
        # Also emit sub-parts for compound identifiers/hyphenated terms.
        if any(c in term for c in "._-:/") or _CAMEL.search(term) and not term.islower():
            for part in _split_identifier(term):
                p = part.lower()
                if p != low:
                    tokens.append(p)
    if not keep_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]
    return tokens
