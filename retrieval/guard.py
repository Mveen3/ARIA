"""Index Compatibility Guard (Architecture §24).

"At startup and before any query, verify that each index's stamped schema version
and embedding-model identity match the current Provisioning Plan. On mismatch,
block retrieval and require re-provisioning/rebuild. This is a correctness
invariant: query embeddings are only ever compared against an index built by the
same embedding model and parameters."

A dense vector produced by embedding model A is meaningless against an index built
with model B — the similarity numbers would be silently wrong. The Guard turns
that silent-corruption risk into a loud, explicit block.
"""

from __future__ import annotations

from resource_manager.models import ProvisioningPlan

from .models import IndexStamp


class IndexIncompatibleError(RuntimeError):
    """Raised when an index's stamp does not match the current Provisioning Plan."""


def make_stamp(plan: ProvisioningPlan, *, embedding_dim: int, created_at: str) -> IndexStamp:
    """Stamp to write alongside a freshly built index (§23)."""
    return IndexStamp(
        schema_version=plan.index_schema_version,
        embedding_model_id=plan.embedding_model_id,
        embedding_model_version=plan.embedding_model_version,
        embedding_dim=embedding_dim,
        chunk_prose_tokens=plan.chunk_prose_tokens,
        chunk_prose_overlap_tokens=plan.chunk_prose_overlap_tokens,
        tokenizer_id=plan.tokenizer_id,
        created_at=created_at,
    )


def check(stamp: IndexStamp, plan: ProvisioningPlan) -> None:
    """Raise IndexIncompatibleError if the index cannot be trusted against ``plan``."""
    mismatches: list[str] = []
    if stamp.schema_version != plan.index_schema_version:
        mismatches.append(
            f"schema {stamp.schema_version} != plan {plan.index_schema_version}")
    if stamp.embedding_model_id != plan.embedding_model_id:
        mismatches.append(
            f"embedding model {stamp.embedding_model_id} != plan {plan.embedding_model_id}")
    if stamp.embedding_model_version != plan.embedding_model_version:
        mismatches.append(
            f"embedding version {stamp.embedding_model_version} "
            f"!= plan {plan.embedding_model_version}")
    if stamp.chunk_prose_tokens != plan.chunk_prose_tokens:
        mismatches.append(
            f"chunk size {stamp.chunk_prose_tokens} != plan {plan.chunk_prose_tokens}")
    if mismatches:
        raise IndexIncompatibleError(
            "Index is incompatible with the current Provisioning Plan and cannot be "
            "queried (§24). Rebuild the index (re-ingest). Mismatches: "
            + "; ".join(mismatches))
