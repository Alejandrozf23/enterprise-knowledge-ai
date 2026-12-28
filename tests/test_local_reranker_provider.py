import sys
from types import ModuleType
import pytest
from eka.infrastructure.ml.local_reranker_provider import LocalRerankerProvider, MODEL_NAME


class Array:
    def __init__(self, rows): self.rows = rows
    def tolist(self): return self.rows


class FakeModel:
    def __init__(self, name, **kwargs):
        self.name, self.kwargs = name, kwargs
        self.rows = [-3., 2.]
        self.calls = []
    def tokenizer(self, query, document, **kwargs):
        assert kwargs == {'add_special_tokens': True, 'truncation': False}
        return {'input_ids': list(range(len(query.split()) + len(document.split()) + 3))}
    def predict(self, pairs, **kwargs):
        self.calls.append((pairs, kwargs))
        return Array(self.rows)


@pytest.fixture
def provider(monkeypatch):
    # No real torch or sentence-transformers dependency in ordinary CI.
    torch, nn = ModuleType('torch'), ModuleType('torch.nn')
    class Identity: pass
    nn.Identity = Identity
    torch.nn = nn
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'torch.nn', nn)
    return LocalRerankerProvider(revision='a'*40, batch_size=4,
                                 max_length=8, model_factory=FakeModel)


def test_order_and_raw_scores(provider):
    assert provider.score('q', ['one', 'two']) == [-3., 2.]
    model = provider._model
    assert model.name == MODEL_NAME
    assert model.kwargs['local_files_only'] is True
    assert model.kwargs['trust_remote_code'] is False
    assert model.kwargs['device'] == 'cpu'
    assert model.calls[0][0] == [('q','one'),('q','two')]
    assert model.calls[0][1]['batch_size'] == 4
    assert type(model.calls[0][1]['activation_fn']).__name__ == 'Identity'
    assert provider.model_id.endswith(':logits:max8')


@pytest.mark.parametrize('rows', [[1], [1,2,3], [[1],[2]], [True,1], ['2',1], [float('nan'),1], [1,float('inf')], 1])
def test_rejects_invalid_output(provider, rows):
    provider._model.rows = rows
    with pytest.raises((TypeError, ValueError)):
        provider.score('q', ['a','b'])


@pytest.mark.parametrize('query,docs', [('', ['a']), ('q','a'), ('q',['']), ('q',[None]), ('q',['one two three four five six'])])
def test_rejects_invalid_pairs_before_inference(provider, query, docs):
    with pytest.raises((TypeError, ValueError)):
        provider.score(query,docs)
    assert not provider._model.calls


def test_empty(provider):
    assert provider.score('q', []) == []
    assert not provider._model.calls


@pytest.mark.parametrize('kwargs', [{'revision':'main'}, {'batch_size':True}, {'batch_size':0}, {'max_length':0}])
def test_configuration(kwargs):
    config = dict(revision='a'*40, model_factory=FakeModel)
    config.update(kwargs)
    with pytest.raises((TypeError,ValueError)):
        LocalRerankerProvider(**config)
