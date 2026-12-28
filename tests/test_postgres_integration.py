import os
from uuid import uuid4
import pytest
from eka.infrastructure.postgres.database_config import connect_database
from eka.infrastructure.postgres.postgres_document_repository import PostgresDocumentRepository
from eka.persistence.document_repository import PersistenceConflict
from test_document_repository import make_artifact

pytestmark = pytest.mark.skipif(os.getenv('EKA_DB_INTEGRATION') != '1', reason='Explicit database integration opt-in')


@pytest.fixture
def repository():
    return PostgresDocumentRepository(connect_database)


def test_persist_and_replay(repository):
    artifact = make_artifact(title='integration ' + uuid4().hex)
    did = artifact['documents'][0]['document_id']
    repository.save_artifact(artifact)
    repository.save_artifact(artifact)
    with connect_database() as conn:
        assert conn.execute('SELECT count(*) FROM documents WHERE document_id=%s',(did,)).fetchone() == (1,)
        assert conn.execute('SELECT count(*) FROM chunks WHERE document_id=%s',(did,)).fetchone() == (1,)


def test_conflict_rolls_back(repository):
    first, second = sorted(
        [make_artifact(title=uuid4().hex) for _ in range(2)],
        key=lambda artifact: artifact['documents'][0]['document_id'],
    )
    did = second['documents'][0]['document_id']
    with connect_database() as conn:
        conn.execute('INSERT INTO documents (document_id,title,content) VALUES (%s,%s,%s)',(did,'conflicting title','conflicting content'))
    # Sorted identities ensure the first insert precedes the conflict.
    combined = {'schema_version':1,'chunking':first['chunking'],'documents':first['documents']+second['documents']}
    with pytest.raises(PersistenceConflict):
        repository.save_artifact(combined)
    with connect_database() as conn:
        assert conn.execute('SELECT count(*) FROM documents WHERE document_id=%s',(first['documents'][0]['document_id'],)).fetchone() == (0,)


def test_chunk_conflict_rolls_back(repository):
    import psycopg
    old = make_artifact(title='old ' + uuid4().hex)
    new = make_artifact(title='new ' + uuid4().hex)
    doc = old['documents'][0]
    with connect_database() as conn:
        conn.execute('INSERT INTO documents(document_id,title,content) VALUES (%s,%s,%s)',(doc['document_id'],doc['title'],doc['content']))
        conn.execute('INSERT INTO chunks(chunk_id,document_id,chunk_index,content,word_count) VALUES (%s,%s,0,%s,1)',('wrong-'+uuid4().hex,doc['document_id'],'wrong'))
    combined = {'schema_version':1,'chunking':old['chunking'],'documents':old['documents']+new['documents']}
    with pytest.raises(psycopg.errors.UniqueViolation):
        repository.save_artifact(combined)
    with connect_database() as conn:
        assert conn.execute('SELECT count(*) FROM documents WHERE document_id=%s',(new['documents'][0]['document_id'],)).fetchone() == (0,)


def test_delete_denied():
    import psycopg
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with connect_database() as conn:
            conn.execute('DELETE FROM documents WHERE document_id=%s',('nonexistent',))


def test_pipeline_artifact(repository):
    from eka.infrastructure.aws.document_persistence import build_persisted_batch
    title = 'pipeline ' + uuid4().hex
    artifact = build_persisted_batch('demo', 'incoming/demo.json', {
        'documents': [{'title': title, 'content': 'Cloud storage', 'word_count': 2}],
        'stats': {'total': 1, 'unique': 1, 'duplicates': 0},
    })
    repository.save_artifact(artifact)
    did = artifact['documents'][0]['document_id']
    with connect_database() as conn:
        assert conn.execute('SELECT title FROM documents WHERE document_id=%s', (did,)).fetchone() == (title,)
        assert conn.execute('SELECT count(*) FROM chunks WHERE document_id=%s', (did,)).fetchone() == (1,)
