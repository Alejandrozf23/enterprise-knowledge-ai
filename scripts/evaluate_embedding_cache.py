from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
import json
from pathlib import Path
from threading import Barrier, Lock
from time import perf_counter, sleep
from uuid import uuid4
from eka.evaluation.ann_metrics import percentile
from eka.embeddings.cached_embedding_provider import CachedEmbeddingProvider
from eka.infrastructure.postgres.postgres_embedding_cache_repository import PostgresEmbeddingCacheRepository


class CountingProvider:
    model_id = 'synthetic/cache-lab:v1:3'
    dimensions = 3
    def __init__(self):
        self.calls = 0
        self.lock = Lock()
    def embed(self, texts):
        with self.lock:
            self.calls += len(texts)
        sleep(.15)
        return [[1.,0.,0.] for _ in texts]


def experiment(connect, workers, scope):
    provider = CountingProvider()
    barrier = Barrier(workers)
    def run(_):
        barrier.wait(timeout=30)
        start = perf_counter()
        cache = CachedEmbeddingProvider(provider, PostgresEmbeddingCacheRepository(connect), scope=scope)
        result = cache.embed(['same synthetic input'])
        return result, (perf_counter()-start)*1000
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(run, range(workers)))
    if provider.calls != 1 or any(v != [[1.,0.,0.]] for v,_ in results):
        raise RuntimeError('concurrency validation failed')
    # A fresh decorator uses the same persistent row.
    cold_process = CachedEmbeddingProvider(provider, PostgresEmbeddingCacheRepository(connect), scope=scope)
    assert cold_process.embed(['same synthetic input']) == [[1.,0.,0.]]
    assert provider.calls == 1
    with connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT count(*), count(*) FILTER (WHERE status='READY') FROM public.embedding_cache WHERE scope=%s", (scope,))
            counts = cursor.fetchone()
    if counts != (1, 1):
        raise RuntimeError('expected exactly one READY row')
    latencies = [t for _,t in results]
    return {'scope':scope,'workers':workers,'provider_calls':provider.calls,
            'potential_redundant_calls_avoided':workers-1,
            'ready_rows':counts[1], 'latencies_ms':latencies,
            'p50_ms':percentile(latencies,50), 'p95_ms':percentile(latencies,95),
            'p99_ms':percentile(latencies,99), 'persistent_hit':True}


def main():
    import psycopg
    password = getpass('PostgreSQL eka_app password: ')
    def connect():
        return psycopg.connect(host='127.0.0.1',port=5433,dbname='eka',user='eka_app',password=password,connect_timeout=5)
    run_id = uuid4().hex
    experiments = [experiment(connect,n,f'p95-bench-{run_id}-{n}') for n in (10,50)]
    report={'provider':'simulated; no cloud inference',
            'timing':'single host, separate DB connections, includes connection and polling overhead',
            'experiments':experiments}
    target=Path('reports/embedding_cache.json')
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    for e in experiments:
        print(f"workers={e['workers']} provider_calls={e['provider_calls']} avoided={e['potential_redundant_calls_avoided']}")
    print('CACHE BENCHMARK PASSED:',target)

if __name__=='__main__': main()
