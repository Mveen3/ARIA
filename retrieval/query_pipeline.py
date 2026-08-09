"""Query classification and strategy selection (Architecture §24).

"Classify each query with cheap heuristics (patterns for exact references,
comparisons, code symbols; length and keyword signals) and select a strategy. A
model-based classifier is an optional extension, never a core dependency."

    | Query type | Intent                          | Strategy          |
    | Lexical     | exact identifier/section/symbol | Sparse (BM25)     |
    | Factoid     | direct semantic lookup          | Dense + rerank    |
    | Complex     | conceptual / trade-off          | Hybrid + rerank   |

Whether rerank actually runs is decided later by the class gate (§24); this only
picks the *strategy*.
"""

from __future__ import annotations

import re

_CODE_SYMBOL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:[._:]{1,2}[A-Za-z0-9_]+)+|[A-Za-z0-9_]+\(")
# snake_case (letter_letter) or camelCase/PascalCase (adjacent lower→UPPER anywhere).
_SNAKE_OR_CAMEL = re.compile(r"[A-Za-z0-9]_[A-Za-z0-9]|[a-z][A-Z]")
_LOCATOR = re.compile(r"\b(line|lines|section|chapter|page|§)\s*\d|\.\w{1,4}\b")
_COMPARISON = re.compile(
    r"\b(vs|versus|compare|comparison|difference|differ|trade-?off|"
    r"why|how does|pros and cons|better|advantage|disadvantage)\b", re.IGNORECASE)


def classify(query: str) -> str:
    """Return 'lexical' | 'factoid' | 'complex'."""
    q = query.strip()
    words = q.split()

    # Lexical: contains code symbols / identifiers / explicit locators, and is not
    # a long conceptual question.
    has_symbol = bool(_CODE_SYMBOL.search(q) or _SNAKE_OR_CAMEL.search(q)
                      or _LOCATOR.search(q) or '"' in q or "'" in q)
    if has_symbol and len(words) <= 8 and not _COMPARISON.search(q):
        return "lexical"

    # Complex: comparisons/trade-offs, or long multi-clause questions.
    if _COMPARISON.search(q) or len(words) >= 16 or q.count(",") + q.count(" and ") >= 2:
        return "complex"

    return "factoid"


def strategy_for(query_type: str) -> str:
    return {
        "lexical": "sparse",
        "factoid": "dense+rerank",
        "complex": "hybrid+rerank",
    }.get(query_type, "hybrid+rerank")
