from contextlib import contextmanager
import json
from uuid import uuid4
from eka.embeddings.embedding_cache import ClaimResult, ClaimState, Lease, cache_vector, positive_seconds

KEY = 'scope=%s AND model_id=%s AND dimensions=%s AND content_hash=%s'


class PostgresEmbeddingCacheRepository:
    def __init__(self, connection_factory):
        self._connect = connection_factory

    @contextmanager
    def _cursor(self):
        # Factory must return a fresh psycopg connection, not a shared session.
        with self._connect() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute('SET TRANSACTION ISOLATION LEVEL READ COMMITTED')
                    cur.execute("SET LOCAL statement_timeout = '5s'")
                    cur.execute("SET LOCAL lock_timeout = '3s'")
                    yield cur

    def claim(self, key, lease_seconds):
        seconds = positive_seconds(lease_seconds)
        owner = uuid4()
        with self._cursor() as cur:
            # Fast path: immutable READY rows need no write lock.
            cur.execute(f"SELECT embedding::text FROM public.embedding_cache WHERE {KEY} AND status='READY'", key.params())
            row = cur.fetchone()
            if row is not None:
                return ClaimResult(ClaimState.READY, vector=cache_vector(json.loads(row[0]), key.dimensions))
            cur.execute('''INSERT INTO public.embedding_cache AS c
                (scope, model_id, dimensions, content_hash, status, owner, generation, lease_until)
                VALUES (%s,%s,%s,%s,'PENDING',%s,1,clock_timestamp() + %s * interval '1 second')
                ON CONFLICT (scope, model_id, dimensions, content_hash) DO UPDATE SET
                    status='PENDING', owner=EXCLUDED.owner, generation=c.generation+1,
                    lease_until=clock_timestamp() + %s * interval '1 second',
                    retry_after=NULL, updated_at=clock_timestamp()
                WHERE c.generation < 3 AND (
                    (c.status='PENDING' AND c.lease_until <= clock_timestamp()) OR
                    (c.status='FAILED' AND c.retry_after <= clock_timestamp()))
                RETURNING generation''', (*key.params(), owner, seconds, seconds))
            row = cur.fetchone()
            if row is not None:
                return ClaimResult(ClaimState.CLAIMED, lease=Lease(key, owner, row[0]))
            # Separate statement under READ COMMITTED sees the committed winner.
            cur.execute(f'''SELECT status, embedding::text,
                generation >= 3 AND (status='FAILED' OR
                    (status='PENDING' AND lease_until <= clock_timestamp()))
                FROM public.embedding_cache WHERE {KEY}''', key.params())
            row = cur.fetchone()
            if row is None:
                return ClaimResult(ClaimState.WAIT)
            status, vector, exhausted = row
            if status == 'READY':
                return ClaimResult(ClaimState.READY, vector=cache_vector(json.loads(vector), key.dimensions))
            return ClaimResult(ClaimState.EXHAUSTED if exhausted else ClaimState.WAIT)

    def publish(self, lease, vector):
        vector = cache_vector(vector, lease.key.dimensions)
        payload = json.dumps(vector, allow_nan=False, separators=(',', ':'))
        with self._cursor() as cur:
            cur.execute(f'''UPDATE public.embedding_cache SET status='READY',
                embedding=%s::vector, owner=NULL, lease_until=NULL, retry_after=NULL,
                updated_at=clock_timestamp()
                WHERE {KEY} AND status='PENDING' AND owner=%s AND generation=%s
                AND lease_until > clock_timestamp()''',
                (payload, *lease.key.params(), lease.owner, lease.generation))
            return cur.rowcount == 1

    def fail(self, lease):
        with self._cursor() as cur:
            cur.execute(f'''UPDATE public.embedding_cache SET status='FAILED',
                owner=NULL, lease_until=NULL, retry_after=clock_timestamp()+interval '1 second',
                updated_at=clock_timestamp()
                WHERE {KEY} AND status='PENDING' AND owner=%s AND generation=%s
                AND lease_until > clock_timestamp()''',
                (*lease.key.params(), lease.owner, lease.generation))
            return cur.rowcount == 1
