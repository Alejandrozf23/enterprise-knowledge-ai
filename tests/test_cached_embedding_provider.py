from threading import Lock
from uuid import uuid4
import pytest
from eka.embeddings.cached_embedding_provider import CachedEmbeddingProvider
from eka.embeddings.embedding_cache import ClaimResult, ClaimState, Lease, CacheLeaseLost, CacheWaitTimeout, CacheAttemptsExhausted


class MemoryCache:
    def __init__(self):
        self.ready = {}
        self.failed = 0
        self.lock = Lock()
        self.pending = {}

    def claim(self, key, seconds):
        with self.lock:
            if key in self.ready:
                return ClaimResult(ClaimState.READY, vector=self.ready[key])
            if key in self.pending:
                return ClaimResult(ClaimState.WAIT)
            lease = Lease(key, uuid4(), 1)
            self.pending[key] = lease
            return ClaimResult(ClaimState.CLAIMED, lease=lease)

    def publish(self, lease, vector):
        with self.lock:
            if self.pending.get(lease.key) != lease:
                return False
            del self.pending[lease.key]
            self.ready[lease.key] = vector
            return True

    def fail(self, lease):
        self.failed += 1
        self.pending.pop(lease.key, None)
        return True


class Provider:
    model_id = 'fake:v1'
    dimensions = 3
    def __init__(self):
        self.calls = 0
    def embed(self, texts):
        self.calls += 1
        return [[1,0,0] if t == 'A' else [0,1,0] for t in texts]


def test_batch_and_hits():
    p, c = Provider(), MemoryCache()
    wrapper = CachedEmbeddingProvider(p,c)
    result = wrapper.embed(['A','B','A','A','B'])
    assert result == [[1,0,0],[0,1,0],[1,0,0],[1,0,0],[0,1,0]]
    assert p.calls == 2
    result[0][0] = 9
    assert result[2][0] == 1
    assert wrapper.embed(['A','B']) == [[1,0,0],[0,1,0]]
    assert p.calls == 2


def test_scope_isolation():
    p, c = Provider(), MemoryCache()
    for scope in ['a','b']:
        CachedEmbeddingProvider(p,c,scope=scope).embed(['A'])
    assert p.calls == 2


def test_model_isolation():
    p,c=Provider(),MemoryCache()
    CachedEmbeddingProvider(p,c).embed(['A'])
    p.model_id='fake:v2'
    CachedEmbeddingProvider(p,c).embed(['A'])
    assert p.calls == 2


def test_empty_and_validation_before_work():
    p,c=Provider(),MemoryCache()
    w=CachedEmbeddingProvider(p,c)
    assert w.embed([])==[]
    with pytest.raises(ValueError): w.embed(['A',' '])
    with pytest.raises(TypeError): w.embed('A')
    assert p.calls==0


@pytest.mark.parametrize('returned', [[], [[0,0,0]], [[1,0,0],[1,0,0]]])
def test_bad_provider_output(returned):
    p,c=Provider(),MemoryCache()
    p.embed=lambda texts: returned
    with pytest.raises(ValueError): CachedEmbeddingProvider(p,c).embed(['A'])
    assert c.failed==1 and not c.ready


def test_provider_error():
    p,c=Provider(),MemoryCache()
    def fail(texts): raise OSError('offline')
    p.embed=fail
    with pytest.raises(OSError): CachedEmbeddingProvider(p,c).embed(['A'])
    assert c.failed==1


def test_lost_lease():
    p,c=Provider(),MemoryCache()
    c.publish=lambda *args: False
    with pytest.raises(CacheLeaseLost): CachedEmbeddingProvider(p,c).embed(['A'])
    assert p.calls==1 and c.failed==0


def test_wait_timeout():
    p,c=Provider(),MemoryCache()
    c.claim=lambda *args: ClaimResult(ClaimState.WAIT)
    with pytest.raises(CacheWaitTimeout):
        CachedEmbeddingProvider(p,c,wait_seconds=.02,poll_seconds=.005).embed(['A'])
    assert p.calls==0


def test_exhausted():
    p,c=Provider(),MemoryCache()
    c.claim=lambda *args: ClaimResult(ClaimState.EXHAUSTED)
    with pytest.raises(CacheAttemptsExhausted): CachedEmbeddingProvider(p,c).embed(['A'])
    assert p.calls==0


def test_identity_mutation():
    p,c=Provider(),MemoryCache()
    w=CachedEmbeddingProvider(p,c)
    p.model_id='other'
    with pytest.raises(ValueError): w.embed(['A'])
