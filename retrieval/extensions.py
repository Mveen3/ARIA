"""Optional retrieval extensions (Architecture §24, §32 — Phase 8).

"Optional extensions (disabled by default, gated by class and explicit
enablement): HyDE (LLM drafts a hypothetical answer whose embedding bridges
vocabulary gaps) and multi-hop decomposition (split a multi-part question,
retrieve per sub-question, merge). Both cost additional inference passes and are
enabled only on higher classes where the latency budget allows."

Both are implemented behind the **Query Pipeline contract** (§32 extension
points): they transform the query (or the query list) before retrieval and merge
results after. Neither changes the Retriever's interface, so they can be switched
on and off purely by configuration.
"""

from __future__ import annotations

import re

from .fusion import reciprocal_rank_fusion
from .models import RetrievalResult, ScoredChunk

# --------------------------------------------------------------------- HyDE --
_HYDE_PROMPT = (
    "<|im_start|>system\nYou write brief, factual passages.<|im_end|>\n"
    "<|im_start|>user\nWrite a short (2-3 sentence) passage that would answer this "
    "question, as if excerpted from documentation. Do not say you are unsure; just "
    "write a plausible passage.\n\nQuestion: {q}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def hyde_expand(query: str, gateway, *, max_tokens: int = 96) -> str:
    """Draft a hypothetical answer for `query` and return it.

    The point (§24): a user's question and the document that answers it often
    share little vocabulary. A *hypothetical answer* looks like the target
    document, so its embedding lands nearer the right chunks. We retrieve with
    "query + hypothetical answer" so the original intent is preserved too.
    """
    from inference.models import BoundaryType

    handle = gateway.prefill(_HYDE_PROMPT.split("<|im_start|>user")[0])
    suffix = "<|im_start|>user" + _HYDE_PROMPT.split("<|im_start|>user", 1)[1].format(q=query)
    out = []
    for chunk in gateway.generate_stream(handle, suffix, max_tokens=max_tokens,
                                         stop=("<|im_end|>",)):
        if chunk.type == BoundaryType.TOKEN:
            out.append(chunk.text)
    return "".join(out).strip()


def hyde_query(query: str, hypothetical: str) -> str:
    """Combine the original query with its hypothetical answer for embedding."""
    return f"{query}\n\n{hypothetical}" if hypothetical else query


# ---------------------------------------------------------------- multi-hop --
_DECOMPOSE_PROMPT = (
    "<|im_start|>system\nYou split complex questions into simpler ones.<|im_end|>\n"
    "<|im_start|>user\nSplit this question into 2-3 standalone sub-questions, one "
    "per line, no numbering, no commentary. If it is already simple, repeat it "
    "once.\n\nQuestion: {q}<|im_end|>\n<|im_start|>assistant\n"
)
_MAX_SUBQUESTIONS = 3


def decompose(query: str, gateway, *, max_tokens: int = 96) -> list[str]:
    """Split a multi-part question into sub-questions (§24 multi-hop)."""
    from inference.models import BoundaryType

    handle = gateway.prefill(_DECOMPOSE_PROMPT.split("<|im_start|>user")[0])
    suffix = "<|im_start|>user" + _DECOMPOSE_PROMPT.split("<|im_start|>user", 1)[1].format(q=query)
    out = []
    for chunk in gateway.generate_stream(handle, suffix, max_tokens=max_tokens,
                                         stop=("<|im_end|>",)):
        if chunk.type == BoundaryType.TOKEN:
            out.append(chunk.text)
    lines = [re.sub(r"^[\s\-\*\d.)]+", "", l).strip() for l in "".join(out).splitlines()]
    subs = [l for l in lines if len(l.split()) >= 3][:_MAX_SUBQUESTIONS]
    return subs or [query]


def merge_multihop(results: list[RetrievalResult], *, k: int, rrf_k: int = 60,
                   ) -> tuple[ScoredChunk, ...]:
    """Merge per-sub-question results with RRF, de-duplicating by chunk id.

    Rank-based fusion again (§24) — the sub-question result lists are not score-
    comparable, but their *ranks* are.
    """
    by_id: dict[str, ScoredChunk] = {}
    ranked_lists: list[list[str]] = []
    for res in results:
        ids = []
        for sc in res.chunks:
            by_id.setdefault(sc.chunk.id, sc)
            ids.append(sc.chunk.id)
        ranked_lists.append(ids)

    # RRF over string ids: map ids to ints, fuse, map back.
    index = {cid: i for i, cid in enumerate(by_id)}
    rev = {i: cid for cid, i in index.items()}
    fused = reciprocal_rank_fusion(
        [[index[cid] for cid in lst] for lst in ranked_lists], k=rrf_k)
    out = []
    for doc_i, score in fused[:k]:
        sc = by_id[rev[doc_i]]
        out.append(ScoredChunk(chunk=sc.chunk, score=float(score),
                               dense_rank=sc.dense_rank, sparse_rank=sc.sparse_rank,
                               fused_score=float(score), rerank_score=sc.rerank_score))
    return tuple(out)
