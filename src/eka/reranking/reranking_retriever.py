from eka.retrieval.retrieval_models import (
    FusedHit,
    has_query,
    validate_limit,
)
from eka.reranking.reranking_models import RerankedHit


class RerankingRetriever:

    def __init__(
        self,
        retriever,
        provider,
        *,
        candidate_k=10,
    ):
        validate_limit(candidate_k)

        if not callable(getattr(retriever, "search", None)):
            raise TypeError("invalid retriever")

        if not callable(getattr(provider, "score", None)):
            raise TypeError("invalid reranker provider")

        model_id = provider.model_id

        if not isinstance(model_id, str):
            raise TypeError("model ID must be a string")

        if not model_id.strip():
            raise ValueError("invalid model ID")

        self._retriever = retriever
        self._provider = provider
        self._model_id = model_id
        self._candidate_k = candidate_k

    def rerank(self, query, candidates, *, top_k=5):
        validate_limit(top_k)

        if top_k > self._candidate_k:
            raise ValueError("top_k exceeds candidate_k")

        if not has_query(query):
            return []

        if not isinstance(candidates, (list, tuple)):
            raise TypeError("invalid candidates")

        if len(candidates) > self._candidate_k:
            raise ValueError("candidate limit exceeded")

        seen = set()

        for candidate in candidates:
            if not isinstance(candidate, FusedHit):
                raise TypeError("expected FusedHit")

            if candidate.chunk_id in seen:
                raise ValueError("duplicate candidate")

            seen.add(candidate.chunk_id)

        if not candidates:
            return []

        if self._provider.model_id != self._model_id:
            raise ValueError("reranker model changed")

        scores = self._provider.score(
            query,
            [hit.content for hit in candidates],
        )

        if not isinstance(scores, (list, tuple)):
            raise TypeError("invalid reranker scores")

        if len(scores) != len(candidates):
            raise ValueError("score count mismatch")

        if self._provider.model_id != self._model_id:
            raise ValueError("reranker model changed")

        ranked = [
            RerankedHit(
                candidate=hit,
                original_rank=rank,
                reranker_score=score,
                reranker_model_id=self._model_id,
            )
            for rank, (hit, score) in enumerate(
                zip(candidates, scores, strict=True),
                start=1,
            )
        ]

        ranked.sort(
            key=lambda hit: (
                -hit.reranker_score,
                hit.original_rank,
            )
        )

        return ranked[:top_k]

    def search(self, query, *, top_k=5):
        validate_limit(top_k)

        if top_k > self._candidate_k:
            raise ValueError("top_k exceeds candidate_k")

        if not has_query(query):
            return []

        candidates = self._retriever.search(
            query,
            top_k=self._candidate_k,
        )

        return self.rerank(
            query,
            candidates,
            top_k=top_k,
        )