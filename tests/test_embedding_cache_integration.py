import os
from time import monotonic, sleep
from uuid import uuid4
import pytest
from eka.embeddings.embedding_cache import CacheKey, ClaimState
from eka.infrastructure.postgres.postgres_embedding_cache_repository import PostgresEmbeddingCacheRepository
from scripts.evaluate_embedding_cache import experiment

pytestmark = pytest.mark.skipif(os.getenv('EKA_CACHE_INTEGRATION') != '1', reason='requires disposable PostgreSQL integration database')

@pytest.fixture
def connect():
    import psycopg
    def factory():
        return psycopg.connect(host='127.0.0.1', port=5433, dbname='eka', user='eka_app',
                               password=os.environ['EKA_DB_PASSWORD'], connect_timeout=5)
    return factory

@pytest.fixture
def cache(connect):
    return PostgresEmbeddingCacheRepository(connect)

@pytest.fixture
def key():
    return CacheKey.from_text('p95-test-'+uuid4().hex, 'fake:v1', 3, 'A')


def eventually_claim(cache,key):
    deadline=monotonic()+5
    while monotonic()<deadline:
        r=cache.claim(key,10)
        if r.state is ClaimState.CLAIMED: return r.lease
        sleep(.05)
    pytest.fail('lease was not reclaimed')


def test_claim_publish_and_hit(cache,key):
    a=cache.claim(key,10)
    assert a.state is ClaimState.CLAIMED
    assert cache.claim(key,10).state is ClaimState.WAIT
    assert cache.publish(a.lease,(1,0,0))
    assert not cache.publish(a.lease,(0,1,0))
    r=cache.claim(key,10)
    assert r.state is ClaimState.READY and r.vector==(1.,0.,0.)


def test_expired_owner_fenced(cache,key):
    a=cache.claim(key,.1).lease
    b=eventually_claim(cache,key)
    assert b.generation==2 and b.owner!=a.owner
    assert not cache.publish(a,(1,0,0))
    assert not cache.fail(a)
    assert cache.publish(b,(0,1,0))
    assert cache.claim(key,10).vector==(0.,1.,0.)


def test_failed_retry_and_budget(cache,key):
    a=cache.claim(key,10).lease
    assert cache.fail(a)
    assert cache.claim(key,10).state is ClaimState.WAIT
    b=eventually_claim(cache,key)
    assert b.generation==2 and cache.fail(b)
    c=eventually_claim(cache,key)
    assert c.generation==3 and cache.fail(c)
    assert cache.claim(key,10).state is ClaimState.EXHAUSTED


def test_concurrent_workers(connect):
    assert experiment(connect,10,'p95-test-'+uuid4().hex)['provider_calls']==1


def test_scope_isolation(cache,key):
    other=CacheKey('other-'+uuid4().hex,key.model_id,key.dimensions,key.content_hash)
    a=cache.claim(key,10).lease
    assert cache.publish(a,(1,0,0))
    assert cache.claim(other,10).state is ClaimState.CLAIMED


def test_expired_without_reclaim(cache,key):
    a=cache.claim(key,.05).lease
    sleep(.15)
    assert not cache.publish(a,(1,0,0))


def test_no_connection_held_during_provider_call(connect,key):
    from eka.embeddings.cached_embedding_provider import CachedEmbeddingProvider
    opened = []
    def factory():
        conn = connect()
        opened.append(conn)
        return conn
    class Provider:
        model_id = key.model_id
        dimensions = key.dimensions
        def embed(self, texts):
            assert opened and all(conn.closed for conn in opened)
            return [[.1,.2,.3]]
    wrapper = CachedEmbeddingProvider(Provider(), PostgresEmbeddingCacheRepository(factory), scope=key.scope)
    first = wrapper.embed(['A'])
    assert wrapper.embed(['A']) == first
    assert all(conn.closed for conn in opened)
