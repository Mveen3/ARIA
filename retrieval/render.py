"""Human-readable rendering of retrieval results (dev/operator view)."""

from __future__ import annotations

from .models import RetrievalResult


def render_result(result: RetrievalResult, *, snippet_chars: int = 220) -> str:
    out: list[str] = []
    add = out.append
    lat = result.latency
    add("=" * 72)
    add(f" Query: {result.query!r}")
    add(f" type: {result.query_type} · strategy: {result.strategy} · "
        f"reranked: {result.reranked}")
    add(f" latency: {lat.total_ms:.1f} ms  "
        f"(embed {lat.embed_query_ms:.1f} · dense {lat.dense_ms:.1f} · "
        f"sparse {lat.sparse_ms:.1f} · fuse {lat.fuse_ms:.1f} · rerank {lat.rerank_ms:.1f})")
    for n in result.notes:
        add(f" note: {n}")
    add("=" * 72)
    if not result.chunks:
        add(" (no results)")
        return "\n".join(out)
    for i, sc in enumerate(result.chunks, 1):
        src = sc.chunk.source
        loc = ""
        if src.start_line:
            loc = f":{src.start_line}-{src.end_line}"
        sect = f"  [{src.section}]" if src.section else ""
        add(f"\n#{i}  score={sc.score:.4f}  ({src.kind}/{src.language or '—'})"
            f"  dense_rank={sc.dense_rank} sparse_rank={sc.sparse_rank}")
        add(f"    {src.path}{loc}{sect}")
        snippet = " ".join(sc.chunk.text.split())
        if len(snippet) > snippet_chars:
            snippet = snippet[:snippet_chars] + " …"
        add(f"    {snippet}")
    return "\n".join(out)
