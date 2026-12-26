import math
from dataclasses import dataclass
from typing import Protocol


def _text(value: str, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be empty")


def validate_limit(top_k: int) -> None:
    """Match the existing pgvector repository's supported search depth."""
    if type(top_k) is not int:
        raise TypeError("top_k must be an integer")
    if not 1 <= top_k <= 100:
        raise ValueError("top_k must be between 1 and 100")


def has_query(query: str) -> bool:
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    return bool(query.strip())


@dataclass(frozen=True)
class ChunkMetadata:
    chunk_id: str
    document_id: str
    content: str

    def __post_init__(self) -> None:
        for name in ("chunk_id", "document_id", "content"):
            _text(getattr(self, name), name)


@dataclass(frozen=True)
class RetrievalHit:
    chunk_id: str
    document_id: str
    content: str
    score: float
    retriever: str

    def __post_init__(self) -> None:
        ChunkMetadata(self.chunk_id, self.document_id, self.content)
        _text(self.retriever, "retriever")
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
            raise TypeError("score must be numeric, not boolean")
        try:
            score = float(self.score)
        except OverflowError as exc:
            raise ValueError("score outside floating-point range") from exc
        if not math.isfinite(score):
            raise ValueError("score must be finite")
        # Dense cosine similarity may legitimately be negative.
        object.__setattr__(self, "score", score)


@dataclass(frozen=True)
class RankContribution:
    retriever: str
    rank: int
    original_score: float
    weight: float
    rrf_score: float


@dataclass(frozen=True)
class FusedHit:
    chunk_id: str
    document_id: str
    content: str
    score: float
    contributions: tuple[RankContribution, ...]


class Retriever(Protocol):
    def search(self, query: str, *, top_k: int = 5) -> list[RetrievalHit]: ...
