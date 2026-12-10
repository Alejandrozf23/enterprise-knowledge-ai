"""Immutable vector record with explicit embedding-space metadata."""
from dataclasses import dataclass
from vector_math import validate_vector


@dataclass(frozen=True)
class EmbeddingRecord:
    document_id: str
    chunk_id: str
    model_id: str
    dimensions: int
    embedding: tuple[float, ...]

    def __post_init__(self):
        for name in ('document_id', 'chunk_id', 'model_id'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} must be a nonempty string')
        if type(self.dimensions) is not int or self.dimensions <= 0:
            raise ValueError('dimensions must be a positive integer')
        values = validate_vector(self.embedding)
        if len(values) != self.dimensions:
            raise ValueError('dimension mismatch')
        if not any(values):
            raise ValueError('zero embedding')
        object.__setattr__(self, 'embedding', values)

    def to_dict(self):
        return {'document_id': self.document_id, 'chunk_id': self.chunk_id,
                'model_id': self.model_id, 'dimensions': self.dimensions,
                'embedding': list(self.embedding)}
