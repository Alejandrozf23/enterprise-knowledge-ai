import pytest
from eka.embeddings.document_embedding import embed_artifact


class FakeProvider:
    model_id = 'fake-v1'
    dimensions = 2
    def __init__(self): self.calls = []
    def embed(self, texts):
        self.calls.append(list(texts))
        return [[float(len(text)),1.] for text in texts]


def artifact():
    return {'schema_version':1,'documents':[{'document_id':'d1','chunks':[{'chunk_id':'c1','content':'S3 storage'},{'chunk_id':'c2','content':'IAM'}]},{'document_id':'d2','chunks':[{'chunk_id':'c3','content':'Lambda'}]}]}


def test_batch_order_and_identity():
    p = FakeProvider()
    records = embed_artifact(artifact(),p,batch_size=2)
    assert p.calls == [['S3 storage','IAM'],['Lambda']]
    assert [r.chunk_id for r in records] == ['c1','c2','c3']
    assert [r.document_id for r in records] == ['d1','d1','d2']
    assert records[0].model_id == 'fake-v1'


def test_empty():
    p = FakeProvider()
    assert embed_artifact({'schema_version':1,'documents':[]},p) == []
    assert p.calls == []


@pytest.mark.parametrize('vectors', [[],[[1,2]],[[1],[1],[1]],[[0,0]]*3])
def test_bad_provider(vectors):
    p = FakeProvider()
    p.embed = lambda texts: vectors
    with pytest.raises(ValueError): embed_artifact(artifact(),p)


def test_failure_propagates():
    p = FakeProvider()
    def fail(texts): raise RuntimeError('provider failed')
    p.embed = fail
    with pytest.raises(RuntimeError): embed_artifact(artifact(),p)


def test_invalid_input_before_calls():
    p = FakeProvider()
    data = artifact()
    data['documents'][1]['chunks'][0]['content'] = ' '
    with pytest.raises(ValueError): embed_artifact(data,p)
    assert not p.calls


def test_schema_and_batch_size():
    p = FakeProvider()
    with pytest.raises(ValueError): embed_artifact({'schema_version':2},p)
    with pytest.raises(ValueError): embed_artifact(artifact(),p,batch_size=True)
