from eka.retrieval.rank_fusion import reciprocal_rank_fusion, validate_fusion_config
from eka.retrieval.retrieval_models import (
    ChunkMetadata, FusedHit, RankContribution, RetrievalHit, Retriever,
    has_query, validate_limit,
)


def fuse_hits(
    rankings: dict[str, list[RetrievalHit] | tuple[RetrievalHit, ...]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
    top_k: int = 5,
) -> list[FusedHit]:
    """Fuse hits by chunk ID, preserve provenance and reject identity conflicts."""
    if not isinstance(rankings, dict):
        raise TypeError("rankings must be a dictionary")
    effective = validate_fusion_config(rankings, k=k, weights=weights, top_k=top_k)
    identifiers = {}
    metadata: dict[str, ChunkMetadata] = {}
    provenance: dict[str, list[RankContribution]] = {}

    # Canonical source order makes explanation output stable as well as scores.
    for name in sorted(rankings):
        hits = rankings[name]
        if not isinstance(hits, (list, tuple)):
            raise TypeError("rankings must contain lists or tuples of hits")
        ids = []
        for rank, hit in enumerate(hits, start=1):
            if not isinstance(hit, RetrievalHit):
                raise TypeError("rankings must contain RetrievalHit instances")
            if hit.retriever != name:
                raise ValueError("hit/retriever identity mismatch")
            meta = ChunkMetadata(hit.chunk_id, hit.document_id, hit.content)
            existing = metadata.setdefault(hit.chunk_id, meta)
            if existing != meta:
                raise ValueError("conflicting metadata for the same chunk")
            ids.append(hit.chunk_id)
            weight = effective[name]
            if weight:
                try:
                    value = weight / (k + rank)
                except OverflowError as exc:
                    raise ValueError("RRF contribution outside floating-point range") from exc
                provenance.setdefault(hit.chunk_id, []).append(
                    RankContribution(name, rank, hit.score, weight, value)
                )
        identifiers[name] = ids

    # Keep the student's rank-fusion implementation as the scoring authority.
    fused = reciprocal_rank_fusion(identifiers, k=k, weights=effective, top_k=top_k)
    return [
        FusedHit(cid, metadata[cid].document_id, metadata[cid].content,
                 score, tuple(provenance[cid]))
        for cid, score in fused
    ]


class HybridRetriever:
    """Sequential retrieval with independent candidate and final result limits.

    An enabled retriever's error propagates (strict mode). A disabled, zero-weight
    retriever is not invoked. Each input retriever must be scoped before ranking.
    """

    def __init__(
        self,
        retrievers: dict[str, Retriever],
        *,
        candidate_k: int = 10,
        k: int = 60,
        weights: dict[str, float] | None = None,
    ):
        if not isinstance(retrievers, dict):
            raise TypeError("retrievers must be a dictionary")
        if not retrievers:
            raise ValueError("at least one retriever is required")
        validate_limit(candidate_k)
        self._weights = validate_fusion_config(retrievers, k=k, weights=weights, top_k=1)
        for retriever in retrievers.values():
            if not callable(getattr(retriever, "search", None)):
                raise TypeError("retrievers must implement search")
        self._retrievers = dict(retrievers)
        self._candidate_k = candidate_k
        self._k = k

    def search(self, query: str, *, top_k: int = 5) -> list[FusedHit]:
        validate_limit(top_k)
        if not has_query(query):
            return []
        rankings = {}
        for name, retriever in self._retrievers.items():
            if not self._weights[name]:
                rankings[name] = []
                continue
            hits = retriever.search(query, top_k=self._candidate_k)
            if not isinstance(hits, (list, tuple)):
                raise TypeError("retriever must return a list or tuple of hits")
            if len(hits) > self._candidate_k:
                raise ValueError("retriever exceeded candidate limit")
            rankings[name] = hits
        return fuse_hits(rankings, k=self._k, weights=self._weights, top_k=top_k)
