import pytest
from eka.infrastructure.ml.local_embedding_provider import LocalEmbeddingProvider
from scripts.evaluate_embeddings import evaluate
from eka.embeddings.document_embedding import embed_artifact

SHA = 'a' * 40


class Array:
    def __init__(self, rows):
        self.rows = rows
    def tolist(self):
        return self.rows


class Model:
    max_seq_length = 128
    def __init__(self):
        self.calls = []
        self.rows = None
    def get_embedding_dimension(self):
        return 384
    def tokenizer(self, text, **kwargs):
        assert kwargs == {'add_special_tokens': True, 'truncation': False}
        return {'input_ids': list(range(len(text.split()) + 2))}
    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return Array(self.rows if self.rows is not None else [[1.0] + [0.0]*383 for _ in texts])


@pytest.fixture
def pair():
    model = Model()
    def factory(name, **kwargs):
        assert kwargs['revision'] == SHA and kwargs['device'] == 'cpu'
        assert kwargs['trust_remote_code'] is False
        return model
    return LocalEmbeddingProvider(revision=SHA, model_factory=factory), model


def test_metadata(pair):
    provider, _ = pair
    assert provider.dimensions == 384 and provider.max_seq_length == 128
    assert SHA in provider.model_id


def test_encode_contract(pair):
    provider, model = pair
    assert len(provider.embed(('a', 'b'))) == 2
    assert model.calls[0][0] == ['a', 'b']
    assert model.calls[0][1]['normalize_embeddings'] is True


def test_empty(pair):
    provider, model = pair
    assert provider.embed([]) == [] and not model.calls


@pytest.mark.parametrize('value', ['', ' ', None, 123])
def test_invalid_text(pair, value):
    provider, model = pair
    with pytest.raises(ValueError):
        provider.embed([value])
    assert not model.calls


def test_reject_string_container(pair):
    with pytest.raises(TypeError):
        pair[0].embed('text')


def test_exact_limit(pair):
    assert len(pair[0].embed(['word '*126])) == 1


def test_over_limit_before_inference(pair):
    provider, model = pair
    with pytest.raises(ValueError, match='129 tokens'):
        provider.embed(['valid', 'word '*127])
    assert not model.calls


@pytest.mark.parametrize('rows', [[], [[1.0]], [[0.0]*384], [[float('nan')]+[0.0]*383], [[2.0]+[0.0]*383]])
def test_bad_output(pair, rows):
    provider, model = pair
    model.rows = rows
    with pytest.raises(ValueError):
        provider.embed(['a'])


def test_revision_required():
    with pytest.raises(ValueError):
        LocalEmbeddingProvider(revision='main')


def test_pipeline(pair):
    provider, _ = pair
    records = embed_artifact({'schema_version': 1, 'documents': [{'document_id': 'd', 'chunks': [{'chunk_id': 'c', 'content': 'a'}]}]}, provider)
    assert records[0].chunk_id == 'c' and records[0].model_id == provider.model_id


def test_benchmark(pair):
    report = evaluate(pair[0])
    assert report['query_count'] == 4 and all(len(r['ranking']) == 5 for r in report['results'])
    assert 0 <= report['hit_rate_at_1'] <= 1 and 0 < report['mrr'] <= 1
