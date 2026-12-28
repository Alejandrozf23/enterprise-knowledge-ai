import io
import json
import pytest
from eka.infrastructure.aws.bedrock_embedding_provider import BedrockEmbeddingProvider, MODEL_ID
from scripts.evaluate_embeddings import evaluate


class FakeClient:
    def __init__(self, result=None):
        self.calls = []
        self.result = result
        self.streams = []

    def invoke_model(self, **kwargs):
        self.calls.append(kwargs)
        result = self.result if self.result is not None else {'embedding': [1.0]+[0.0]*511, 'inputTextTokenCount': 10}
        stream = io.BytesIO(json.dumps(result).encode())
        self.streams.append(stream)
        return {'body': stream}


def test_contract_and_usage():
    client = FakeClient()
    provider = BedrockEmbeddingProvider(client)
    assert len(provider.embed(['A','B'])) == 2
    assert provider.dimensions == 512
    assert MODEL_ID in provider.model_id
    assert provider.usage['reported_input_tokens'] == 20
    assert provider.usage['requests_attempted'] == 2
    assert all(s.closed for s in client.streams)
    assert [json.loads(c['body'])['inputText'] for c in client.calls] == ['A','B']
    assert json.loads(client.calls[0]['body']) == {'inputText':'A','dimensions':512,'normalize':True}
    assert client.calls[0]['modelId'] == MODEL_ID


@pytest.mark.parametrize('dimensions', [0, 384, True])
def test_invalid_dimensions(dimensions):
    with pytest.raises(ValueError):
        BedrockEmbeddingProvider(FakeClient(), dimensions=dimensions)


@pytest.mark.parametrize('texts', [['ok',''], [' '], [5], ['x'*50001]])
def test_prevalidation(texts):
    client = FakeClient()
    with pytest.raises(ValueError):
        BedrockEmbeddingProvider(client).embed(texts)
    assert not client.calls


def test_budget():
    client = FakeClient()
    provider = BedrockEmbeddingProvider(client, max_requests=1)
    with pytest.raises(RuntimeError):
        provider.embed(['A','B'])
    assert not client.calls
    provider.embed(['A'])
    with pytest.raises(RuntimeError):
        provider.embed(['B'])
    assert len(client.calls) == 1


@pytest.mark.parametrize('result', [
    {'embedding':[1], 'inputTextTokenCount':1},
    {'embedding':[0]*512, 'inputTextTokenCount':1},
    {'embedding':[2]+[0]*511, 'inputTextTokenCount':1},
    {'embedding':[1]+[0]*511, 'inputTextTokenCount':True},
    {'embedding':[float('nan')]+[0]*511, 'inputTextTokenCount':1},
])
def test_bad_response(result):
    with pytest.raises(ValueError):
        BedrockEmbeddingProvider(FakeClient(result)).embed(['A'])


def test_failure_propagates_and_consumes_budget():
    class Failing:
        def invoke_model(self, **kwargs):
            raise RuntimeError('network')
    provider = BedrockEmbeddingProvider(Failing(), max_requests=1)
    with pytest.raises(RuntimeError, match='network'):
        provider.embed(['A'])
    assert provider.usage['requests_attempted'] == 1
    with pytest.raises(RuntimeError, match='budget'):
        provider.embed(['A'])


def test_benchmark_integration():
    provider = BedrockEmbeddingProvider(FakeClient())
    report = evaluate(provider)
    assert report['query_count'] == 4
    assert provider.usage['requests_attempted'] == 9
    assert report['dimensions'] == 512
