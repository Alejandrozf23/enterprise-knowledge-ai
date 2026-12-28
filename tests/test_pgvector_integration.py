import os
from uuid import uuid4
import pytest
from eka.infrastructure.postgres.database_config import connect_database
from eka.embeddings.embedding_models import EmbeddingRecord
from eka.embeddings.embedding_repository import ModelSpec
from eka.infrastructure.postgres.postgres_embedding_repository import PostgresEmbeddingRepository
from eka.persistence.document_repository import PersistenceConflict

pytestmark = pytest.mark.skipif(os.getenv('EKA_DB_INTEGRATION') != '1', reason='Explicit database integration opt-in')


@pytest.fixture
def fixture():
    prefix = uuid4().hex
    model = ModelSpec(prefix+'-a', 'synthetic', 2, True)
    other = ModelSpec(prefix+'-b', 'synthetic', 3, True)
    same_dim = ModelSpec(prefix+'-c', 'synthetic', 2, True)
    did = prefix+'-doc'
    ids = [prefix+'-'+str(i) for i in range(3)]
    with connect_database() as conn:
        conn.execute('INSERT INTO documents(document_id,title,content) VALUES (%s,%s,%s)', (did,'test','test'))
        for i, cid in enumerate(ids):
            conn.execute('INSERT INTO chunks(chunk_id,document_id,chunk_index,content,word_count) VALUES (%s,%s,%s,%s,1)', (cid,did,i,'test'))
    repo = PostgresEmbeddingRepository(connect_database)
    records = [EmbeddingRecord(did,cid,model.model_id,2,v) for cid,v in zip(ids, [(1,0),(0.6,0.8),(0,1)], strict=True)]
    repo.save(model, records)
    repo.save(other,[EmbeddingRecord(did,ids[0],other.model_id,3,(1,0,0))])
    repo.save(same_dim,[EmbeddingRecord(did,ids[2],same_dim.model_id,2,(1,0))])
    return repo, model, records, ids


def test_exact_ranking_and_isolation(fixture):
    repo, model, _, ids = fixture
    hits = repo.search(model,[1,0],3)
    assert [h.chunk_id for h in hits] == ids
    assert [h.similarity for h in hits] == pytest.approx([1,.6,0], abs=1e-6)


def test_replay(fixture):
    repo, model, records, _ = fixture
    repo.save(model,records)
    assert len(repo.search(model,[1,0],3)) == 3


def test_vector_conflict(fixture):
    repo, model, records, ids = fixture
    with pytest.raises(PersistenceConflict):
        repo.save(model,[EmbeddingRecord(records[0].document_id,ids[0],model.model_id,2,(0,1))])
    assert repo.search(model,[1,0],1)[0].chunk_id == ids[0]


def test_model_conflict(fixture):
    repo, model, _, _ = fixture
    with pytest.raises(PersistenceConflict):
        repo.search(ModelSpec(model.model_id,'other',2,True),[1,0])


def test_scope_and_limit(fixture):
    repo, model, _, ids = fixture
    assert [h.chunk_id for h in repo.search(model,[1,0],1,chunk_ids=ids[1:])] == [ids[1]]
    assert repo.search(model,[1,0],3,chunk_ids=[]) == []
