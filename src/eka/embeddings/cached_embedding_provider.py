import logging
import random
import time
from eka.embeddings.embedding_cache import (
    CacheKey, ClaimState, CacheWaitTimeout, CacheAttemptsExhausted,
    CacheLeaseLost, cache_vector, positive_seconds,
)

logger = logging.getLogger("cached_embedding_provider")


class CachedEmbeddingProvider:
    def __init__(self, provider, repository, *, scope='eka-local',
                 lease_seconds=60, wait_seconds=75, poll_seconds=0.1):
        self._provider = provider
        self._repository = repository
        self._model_id = provider.model_id
        self._dimensions = provider.dimensions
        self._scope = scope
        self._lease_seconds = positive_seconds(lease_seconds)
        self._wait_seconds = positive_seconds(wait_seconds)
        self._poll_seconds = positive_seconds(poll_seconds)
        CacheKey.from_text(scope, self._model_id, self._dimensions, 'validation')

    @property
    def model_id(self):
        return self._model_id

    @property
    def dimensions(self):
        return self._dimensions

    def embed(self, texts):
        if isinstance(texts, (str, bytes)):
            raise TypeError('texts must be a sequence of strings')
        if (self._provider.model_id, self._provider.dimensions) != (self.model_id, self.dimensions):
            raise ValueError('provider identity changed')
        texts = list(texts)
        keys = [CacheKey.from_text(self._scope, self.model_id, self.dimensions, t) for t in texts]
        # Validate all inputs before any external work. Return independent lists.
        resolved = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in resolved:
                resolved[key] = self._resolve(key, text)
        return [list(resolved[key]) for key in keys]

    def _resolve(self, key, text):
        deadline = time.monotonic() + self._wait_seconds
        while True:
            if time.monotonic() >= deadline:
                raise CacheWaitTimeout('cache claim deadline exceeded')
            result = self._repository.claim(key, self._lease_seconds)
            if result.state is ClaimState.READY:
                return cache_vector(result.vector, self.dimensions)
            if result.state is ClaimState.EXHAUSTED:
                raise CacheAttemptsExhausted('cache claim attempts exhausted')
            if result.state is ClaimState.WAIT:
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(remaining, self._poll_seconds * random.uniform(0.5, 1.5)))
                continue
            if result.state is not ClaimState.CLAIMED or result.lease is None:
                raise RuntimeError('invalid cache claim result')
            lease = result.lease
            # No DB connection or transaction is held across inference.
            try:
                vectors = self._provider.embed([text])
                if len(vectors) != 1:
                    raise ValueError('provider returned wrong vector count')
                vector = cache_vector(vectors[0], self.dimensions)
            except Exception:
                try:
                    if not self._repository.fail(lease):
                        logger.warning('cache failure publication rejected: lease lost')
                except Exception:
                    logger.warning('cache failure state could not be recorded')
                raise
            if not self._repository.publish(lease, vector):
                logger.warning('cache publication rejected: lease lost')
                raise CacheLeaseLost('cache lease lost before publication')
            return vector
