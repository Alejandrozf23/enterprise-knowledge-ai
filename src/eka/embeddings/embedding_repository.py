from dataclasses import dataclass
from typing import Protocol, Sequence
import math
import struct

from eka.embeddings.embedding_models import EmbeddingRecord
from eka.embeddings.vector_math import validate_vector


def float32_vector(values, dimensions):
    if type(dimensions) is not int or dimensions <= 0:
        raise ValueError('invalid dimensions')
    values = validate_vector(values)
    if len(values) != dimensions:
        raise ValueError('dimension mismatch')
    try:
        result = tuple(struct.unpack('!f', struct.pack('!f', x))[0] for x in values)
    except (OverflowError, struct.error) as exc:
        raise ValueError('component outside float32 range') from exc
    if not all(math.isfinite(x) for x in result) or not any(result):
        raise ValueError('invalid or zero float32 vector')
    return result


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    provider: str
    dimensions: int
    normalized: bool

    def __post_init__(self):
        for value in (self.model_id, self.provider):
            if not isinstance(value, str) or not value.strip():
                raise ValueError('invalid model metadata')
        if type(self.dimensions) is not int or self.dimensions <= 0:
            raise ValueError('invalid dimensions')
        if type(self.normalized) is not bool:
            raise TypeError('normalized must be bool')

    def vector(self, values):
        result = float32_vector(values, self.dimensions)
        if self.normalized and abs(math.hypot(*result) - 1.0) > 1e-5:
            raise ValueError('expected unit vector')
        return result


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    document_id: str
    title: str
    content: str
    similarity: float


def validate_top_k(top_k):
    if type(top_k) is not int:
        raise TypeError('top_k must be int')
    if not 1 <= top_k <= 100:
        raise ValueError('top_k must be between 1 and 100')


class EmbeddingRepository(Protocol):
    def save(self, model: ModelSpec, records: Sequence[EmbeddingRecord]) -> None: ...
    def search(self, model: ModelSpec, query_vector, top_k: int = 5, *, chunk_ids=None) -> list[SearchHit]: ...
