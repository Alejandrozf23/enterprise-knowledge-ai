import argparse
from dataclasses import asdict
from getpass import getpass
import json
from pathlib import Path
from uuid import uuid4
from eka.embeddings.cached_embedding_provider import CachedEmbeddingProvider
from eka.infrastructure.postgres.database_config import connect_database
from eka.infrastructure.aws.document_persistence import build_persisted_batch
from eka.application.document_pipeline import DocumentPipeline
from eka.embeddings.embedding_repository import ModelSpec
from eka.infrastructure.postgres.postgres_document_repository import PostgresDocumentRepository
from eka.infrastructure.postgres.postgres_embedding_repository import PostgresEmbeddingRepository
from eka.infrastructure.postgres.postgres_embedding_cache_repository import PostgresEmbeddingCacheRepository
from eka.infrastructure.postgres.postgres_pipeline_repository import PostgresPipelineRepository

TEXTS = ['Amazon S3 provides durable object storage.', 'IAM manages access permissions and roles.']


class FakeProvider:
    model_id = 'synthetic/p96:v1:3'
    dimensions = 3
    def embed(self, texts):
        return [[1.,0.,0.] if 'S3' in t else [0.,1.,0.] for t in texts]


class CountingProvider:
    def __init__(self, provider):
        self.provider = provider
        self.calls = 0
        self.texts = 0
    @property
    def model_id(self): return self.provider.model_id
    @property
    def dimensions(self): return self.provider.dimensions
    def embed(self, texts):
        self.calls += 1
        self.texts += len(texts)
        return self.provider.embed(texts)


class InjectedFailure(RuntimeError): pass


class FailSave:
    def save(self, model, records):
        raise InjectedFailure('simulated failure before vector transaction')


def fixture_artifact(tag):
    docs = [{'title': f'p96 {tag} {i}', 'content': text, 'word_count': len(text.split())}
            for i,text in enumerate([TEXTS[0], TEXTS[0], TEXTS[1]])]
    return build_persisted_batch('local-demo', f'incoming/p96-{tag}.json',
        {'documents':docs, 'stats':{'total':3,'unique':3,'duplicates':0}})


def experiment(connect, underlying, provider_name, *, inject_failure=True):
    tag = uuid4().hex
    artifact = fixture_artifact(tag)
    counted = CountingProvider(underlying)
    cached = CachedEmbeddingProvider(counted, PostgresEmbeddingCacheRepository(connect), scope='p96-'+tag)
    model = ModelSpec(cached.model_id, provider_name, cached.dimensions, True)
    docs = PostgresDocumentRepository(connect)
    vectors = PostgresEmbeddingRepository(connect)
    audit = PostgresPipelineRepository(connect)
    if inject_failure:
        try:
            DocumentPipeline(docs, FailSave(), cached, model, audit=audit).process(artifact)
        except InjectedFailure:
            pass
        else:
            raise AssertionError('failure not propagated')
        assert counted.calls == 2 and counted.texts == 2
    before = counted.calls
    pipeline = DocumentPipeline(docs, vectors, cached, model, audit=audit)
    first = pipeline.process(artifact)
    assert first.document_count == first.chunk_count == first.embedding_count == 3
    assert counted.calls == 2 and counted.texts == 2
    after_first = counted.calls
    second = pipeline.process(artifact)
    after_replay = counted.calls
    assert counted.calls == 2 and second.run_id != first.run_id and second.artifact_id == first.artifact_id
    ids = [c['chunk_id'] for d in artifact['documents'] for c in d['chunks']]
    with connect() as conn:
        states = conn.execute('SELECT status,failed_stage,count(*) FROM public.pipeline_runs WHERE artifact_id=%s GROUP BY status,failed_stage ORDER BY status', (first.artifact_id,)).fetchall()
        assert states == ([('COMPLETED',None,2),('FAILED','vector_persistence',1)] if inject_failure else [('COMPLETED',None,2)])
        links = conn.execute('SELECT count(*) FROM public.artifact_documents WHERE artifact_id=%s',(first.artifact_id,)).fetchone()[0]
        stored = conn.execute('SELECT count(*) FROM public.embeddings WHERE model_id=%s AND chunk_id=ANY(%s)',(model.model_id,ids)).fetchone()[0]
        ready = conn.execute("SELECT count(*) FROM public.embedding_cache WHERE scope=%s AND status='READY'",('p96-'+tag,)).fetchone()[0]
    assert (links,stored,ready)==(3,3,2)
    # Use cached document vectors as exact self-query; this is integrity, not semantic quality.
    hits = vectors.search(model,cached.embed([TEXTS[0]])[0],3,chunk_ids=ids)
    assert len(hits)==3 and hits[0].chunk_id in ids[:2] and hits[0].similarity > .99999
    assert counted.calls == 2
    # A separate natural-language query, not included in indexing call counts.
    query = '¿Cómo almacenar objetos en la nube?' if provider_name=='local' else TEXTS[0]
    qvector = underlying.embed([query])[0]
    ranking = vectors.search(model,qvector,3,chunk_ids=ids)
    return {'provider':provider_name,'model_id':model.model_id,'first':asdict(first),'replay':asdict(second),
            'indexing_provider_calls':counted.calls,'indexing_provider_texts':counted.texts,
            'recovery_provider_calls':after_first-before if inject_failure else None,'replay_provider_calls':after_replay-after_first,
            'ready_rows':ready,'lineage_links':links,'stored_embeddings':stored,'run_states':states,
            'self_query_passed':True,'query':query,'query_provider_calls':1,
            'ranking':[asdict(h) for h in ranking]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', help='optional local MiniLM revision; use cached weights only')
    args=parser.parse_args()
    password=getpass('PostgreSQL eka_app password: ')
    def connect(): return connect_database(password=password)
    results=[experiment(connect,FakeProvider(),'synthetic')]
    if args.revision:
        from eka.infrastructure.ml.local_embedding_provider import LocalEmbeddingProvider
        results.append(experiment(connect,LocalEmbeddingProvider(revision=args.revision,local_files_only=True),'local',inject_failure=False))
    target=Path('reports/document_pipeline.json')
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps({'experiments':results},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for r in results:
        print(r['provider'], 'indexing_calls=',r['indexing_provider_calls'],'replay_calls=',r['replay_provider_calls'],'vectors=',r['stored_embeddings'],'links=',r['lineage_links'])
    print('PIPELINE INTEGRATION PASSED:',target)

if __name__=='__main__': main()
