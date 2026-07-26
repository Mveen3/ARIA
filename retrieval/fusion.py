"""Reciprocal Rank Fusion (Architecture §24).

"Dense and sparse candidate lists are merged by Reciprocal Rank Fusion, a
rank-based combiner requiring no score calibration between retrievers." This is
why we don't have to reconcile cosine similarities against BM25 scores — RRF uses
only the *rank* of each item in each list:

    score(d) = Σ_lists  1 / (k + rank_list(d))
"""

from __future__ import annotations


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]], *, k: int = 60,
) -> list[tuple[int, float]]:
    """Fuse ranked lists of doc ids → [(doc_id, fused_score)] sorted desc."""
    fused: dict[int, float] = {}
    for lst in ranked_lists:
        for rank, doc_id in enumerate(lst):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda kv: -kv[1])
