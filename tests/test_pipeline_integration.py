import os
import pytest
from eka.infrastructure.postgres.database_config import connect_database
from scripts.evaluate_document_pipeline import experiment,FakeProvider

pytestmark=pytest.mark.skipif(os.getenv('EKA_PIPELINE_INTEGRATION')!='1',reason='requires disposable PostgreSQL database')


def test_recovery_replay_lineage_and_retrieval():
    report=experiment(connect_database,FakeProvider(),'synthetic')
    assert report['recovery_provider_calls']==0 and report['replay_provider_calls']==0


def test_independent_model():
    from uuid import uuid4
    from scripts.evaluate_document_pipeline import fixture_artifact, CountingProvider
    from eka.embeddings.cached_embedding_provider import CachedEmbeddingProvider
    from eka.application.document_pipeline import DocumentPipeline
    from eka.embeddings.embedding_repository import ModelSpec
    from eka.infrastructure.postgres.postgres_document_repository import PostgresDocumentRepository
    from eka.infrastructure.postgres.postgres_embedding_repository import PostgresEmbeddingRepository
    from eka.infrastructure.postgres.postgres_embedding_cache_repository import PostgresEmbeddingCacheRepository
    from eka.infrastructure.postgres.postgres_pipeline_repository import PostgresPipelineRepository
    tag=uuid4().hex
    artifact=fixture_artifact(tag)
    docs=PostgresDocumentRepository(connect_database)
    vectors=PostgresEmbeddingRepository(connect_database)
    cache=PostgresEmbeddingCacheRepository(connect_database)
    audit=PostgresPipelineRepository(connect_database)
    ids=[c['chunk_id'] for d in artifact['documents'] for c in d['chunks']]
    models=[]
    for name in ('a','b'):
        provider=CountingProvider(FakeProvider())
        provider.provider.model_id='synthetic/p96-'+name+':v1:3'
        cached=CachedEmbeddingProvider(provider,cache,scope=tag)
        model=ModelSpec(cached.model_id,'synthetic',3,True)
        models.append(model)
        DocumentPipeline(docs,vectors,cached,model,audit=audit).process(artifact)
        assert provider.calls==2
    with connect_database() as conn:
        assert conn.execute('SELECT count(*) FROM public.embeddings WHERE chunk_id=ANY(%s)',(ids,)).fetchone()[0]==6
        assert conn.execute('SELECT count(*) FROM public.embedding_cache WHERE scope=%s',(tag,)).fetchone()[0]==4
    for model in models:
        assert len(vectors.search(model,[1,0,0],3,chunk_ids=ids))==3
