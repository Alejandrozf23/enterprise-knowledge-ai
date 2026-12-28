import pytest
from eka.documents.document_models import NormalizedDocument
from eka.documents.document_identity import build_document_id, build_chunk_id
from eka.documents.document_chunking import build_chunks
from eka.persistence.document_persistence_service import artifact_rows, persist_artifact


def make_artifact(text='Amazon S3 provides object storage.', title='aws s3'):
    doc = NormalizedDocument(title, text, len(text.split()))
    did = build_document_id(doc)
    chunks = [{**c, 'chunk_id': build_chunk_id(did, c['chunk_index'], c['content'])}
              for c in build_chunks(doc)]
    return {'schema_version': 1, 'chunking': {'strategy':'fixed','chunk_size':100,'overlap':20},
            'source': {'bucket':'demo','key':'incoming/demo.json'},
            'stats': {'total':1,'unique':1,'duplicates':0},
            'documents': [{**doc.to_dict(), 'document_id':did, 'chunks':chunks}]}


def test_rows():
    artifact = make_artifact()
    docs, chunks = artifact_rows(artifact)
    assert docs[0][0] == chunks[0][1]
    assert chunks[0][-1] == 5


@pytest.mark.parametrize('field,value', [('schema_version',2),('schema_version',True),('chunking',{})])
def test_invalid_schema(field,value):
    artifact = make_artifact()
    artifact[field] = value
    with pytest.raises(ValueError):
        artifact_rows(artifact)


@pytest.mark.parametrize('field,value', [('chunk_id','wrong'),('word_count',0),('content','wrong'),('chunk_index',False)])
def test_invalid_chunk(field,value):
    artifact = make_artifact()
    artifact['documents'][0]['chunks'][0][field] = value
    with pytest.raises(ValueError):
        artifact_rows(artifact)


def test_invalid_document_id():
    artifact = make_artifact()
    artifact['documents'][0]['document_id'] = 'wrong'
    with pytest.raises(ValueError):
        artifact_rows(artifact)


def test_missing_chunk():
    artifact = make_artifact()
    artifact['documents'][0]['chunks'].clear()
    with pytest.raises(ValueError):
        artifact_rows(artifact)


def test_service_delegates():
    class Fake:
        def save_artifact(self, artifact):
            self.saved = artifact
    fake = Fake()
    artifact = make_artifact()
    persist_artifact(artifact, fake)
    assert fake.saved is artifact
