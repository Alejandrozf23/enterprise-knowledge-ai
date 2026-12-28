import math
from dataclasses import dataclass

from eka.retrieval.retrieval_models import FusedHit


@dataclass(frozen=True)
class RerankedHit:
    candidate: FusedHit
    original_rank: int
    reranker_score: float
    reranker_model_id: str

    def __post_init__(self):
        if not isinstance(self.candidate, FusedHit):
            raise TypeError("candidate must be a FusedHit")

        if type(self.original_rank) is not int:
            raise TypeError("original_rank must be an integer")

        if self.original_rank <= 0:
            raise ValueError("original_rank must be positive")

        score = self.reranker_score

        if isinstance(score, bool) or not isinstance(
            score, (int, float)
        ):
            raise TypeError("score must be numeric")

        try:
            score = float(score)
        except OverflowError as exc:
            raise ValueError("score outside float range") from exc

        if not math.isfinite(score):
            raise ValueError("score must be finite")

        if not isinstance(self.reranker_model_id, str):
            raise TypeError("model ID must be a string")

        if not self.reranker_model_id.strip():
            raise ValueError("model ID must not be empty")

        object.__setattr__(self, "reranker_score", score)

    @property
    def chunk_id(self):
        return self.candidate.chunk_id

    @property
    def document_id(self):
        return self.candidate.document_id

    @property
    def content(self):
        return self.candidate.content

    @property
    def retrieval_score(self):
        return self.candidate.score

    @property
    def score(self):
        return self.reranker_score