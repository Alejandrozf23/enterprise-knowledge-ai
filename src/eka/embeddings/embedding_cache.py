from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import math
import struct
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True)
class CacheKey:
    scope: str
    model_id: str
    dimensions: int
    content_hash: str

    def __post_init__(self):
        for value in (self.scope, self.model_id):
            if not isinstance(value, str) or not value.strip() or '\x00' in value:
                raise ValueError('invalid scope or model_id')
        if type(self.dimensions) is not int or self.dimensions <= 0:
            raise ValueError('dimensions must be a positive integer')
        if (not isinstance(self.content_hash, str) or len(self.content_hash) != 64
                or any(c not in '0123456789abcdef' for c in self.content_hash)):
            raise ValueError('invalid SHA-256 digest')

    @classmethod
    def from_text(cls, scope, model_id, dimensions, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('text must be a nonempty string')
        return cls(scope, model_id, dimensions, sha256(text.encode('utf-8')).hexdigest())

    def params(self):
        return self.scope, self.model_id, self.dimensions, self.content_hash


def positive_seconds(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError('duration must be numeric')
    if not math.isfinite(value) or value <= 0:
        raise ValueError('duration must be finite and positive')
    return float(value)


def cache_vector(values, dimensions):
    if not isinstance(values, (list, tuple)) or len(values) != dimensions:
        raise ValueError('vector dimension mismatch')
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError('invalid vector component')
        try:
            component = struct.unpack('!f', struct.pack('!f', value))[0]
        except (OverflowError, struct.error) as exc:
            raise ValueError('component outside float32 range') from exc
        if not math.isfinite(component):
            raise ValueError('nonfinite vector component')
        result.append(component)
    if not any(result):
        raise ValueError('zero vector after float32 conversion')
    return tuple(result)


class ClaimState(Enum):
    CLAIMED = 'claimed'
    READY = 'ready'
    WAIT = 'wait'
    EXHAUSTED = 'exhausted'


@dataclass(frozen=True)
class Lease:
    key: CacheKey
    owner: UUID
    generation: int


@dataclass(frozen=True)
class ClaimResult:
    state: ClaimState
    lease: Lease | None = None
    vector: tuple[float, ...] | None = None


class CacheWaitTimeout(TimeoutError):
    pass


class CacheAttemptsExhausted(RuntimeError):
    pass


class CacheLeaseLost(RuntimeError):
    pass


class EmbeddingCacheRepository(Protocol):
    def claim(self, key: CacheKey, lease_seconds: float) -> ClaimResult: ...
    def publish(self, lease: Lease, vector: tuple[float, ...]) -> bool: ...
    def fail(self, lease: Lease) -> bool: ...
