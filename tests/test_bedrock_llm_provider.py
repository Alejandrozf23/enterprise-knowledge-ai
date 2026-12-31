from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock
import pytest
from eka.generation.generation_errors import GenerationError
from eka.generation.generation_models import GenerationConfig, TokenUsage
from eka.infrastructure.aws.bedrock_llm_provider import BedrockLLMProvider, MODEL_ID
from scripts.evaluate_llm_generation import FakeClient, make_request, CASES

@pytest.fixture
def setup():
    _, question, content, *_ = CASES[0]
    request = make_request(question, content)
    client = Mock(wraps=FakeClient())
    return request, client, BedrockLLMProvider(client)

def test_converse_mapping(setup):
    request, client, provider = setup
    result = provider.generate(request, GenerationConfig())
    payload = client.converse.call_args.kwargs
    assert payload['modelId'] == MODEL_ID
    assert payload['system'] == [{'text': request.messages[0].content}]
    assert payload['messages'][0]['content'][0]['text'] == request.messages[1].content
    assert payload['inferenceConfig'] == {'maxTokens': 256, 'temperature': 0.0}
    assert client.count_tokens.call_args.kwargs['input']['converse'] == {k: payload[k] for k in ('system','messages')}
    assert result.usage == TokenUsage(180, 25, 205)
    assert result.request_digest == request.request_digest

@pytest.mark.parametrize('reason', ['max_tokens','tool_use','content_filtered','guardrail_intervened','stop_sequence'])
def test_stopped_keeps_usage(setup, reason):
    request, client, provider = setup
    response = FakeClient().converse(messages=[{'content':[{'text':request.messages[1].content}]}])
    response.update(stopReason=reason, output=None)
    client.converse.return_value = response
    with pytest.raises(GenerationError) as err:
        provider.generate(request, GenerationConfig())
    assert err.value.usage == TokenUsage(180,25,205)
    assert err.value.stop_reason == reason

@pytest.mark.parametrize('count', [2049, True, -1, 0])
def test_preflight_fails_closed(setup, count):
    request, client, provider = setup
    client.count_tokens.return_value = {'inputTokens':count}
    with pytest.raises(GenerationError):
        provider.generate(request, GenerationConfig())
    client.converse.assert_not_called()

def test_count_api_failure(setup):
    request, client, provider = setup
    client.count_tokens.side_effect = RuntimeError('unavailable')
    with pytest.raises(GenerationError, match='token_preflight_failed'):
        provider.generate(request, GenerationConfig())
    client.converse.assert_not_called()

def test_unknown_usage(setup):
    request, client, provider = setup
    client.converse.side_effect = TimeoutError()
    with pytest.raises(GenerationError) as err:
        provider.generate(request, GenerationConfig())
    assert err.value.usage is None
    assert err.value.potential_input_tokens == 180
    assert err.value.potential_output_tokens == 256
    assert client.converse.call_count == 1

def test_request_limit(setup):
    request, client, _ = setup
    provider = BedrockLLMProvider(client, max_requests=1)
    provider.generate(request, GenerationConfig())
    with pytest.raises(GenerationError, match='request_budget_exhausted'):
        provider.generate(request, GenerationConfig())
    assert client.converse.call_count == 1

@pytest.mark.parametrize('change', [{'provenance': ()}, {'reserved_output_tokens': 1}, {'context_window': 300}])
def test_budget_or_evidence(setup, change):
    request, client, provider = setup
    with pytest.raises(GenerationError):
        provider.generate(replace(request, **change), GenerationConfig())
    client.converse.assert_not_called()

@pytest.mark.parametrize('blocks', [[], [{'text':' '}], [{'toolUse':{}}], [{'text':'ok','toolUse':{}}], [{'text':1}]])
def test_invalid_blocks_keep_usage(setup, blocks):
    request, client, provider = setup
    response = FakeClient().converse(messages=[{'content':[{'text':request.messages[1].content}]}])
    response['output']['message']['content'] = blocks
    original = deepcopy(response)
    client.converse.return_value = response
    with pytest.raises(GenerationError) as err:
        provider.generate(request, GenerationConfig())
    assert err.value.usage == TokenUsage(180,25,205)
    assert response == original


def test_botocore_wire_contract():
    import boto3
    from botocore.config import Config
    from botocore.stub import Stubber
    _, question, content, *_ = CASES[0]
    request = make_request(question, content)
    client = boto3.client('bedrock-runtime', region_name='us-east-1',
                          aws_access_key_id='fake', aws_secret_access_key='fake',
                          config=Config(retries={'total_max_attempts': 1}))
    system = [{'text': request.messages[0].content}]
    messages = [{'role': 'user', 'content': [{'text': request.messages[1].content}]}]
    with Stubber(client) as stub:
        stub.add_response('count_tokens', {'inputTokens': 180},
                          {'modelId': MODEL_ID, 'input': {'converse': {'system': system, 'messages': messages}}})
        stub.add_response('converse', FakeClient().converse(messages=messages),
                          {'modelId': MODEL_ID, 'system': system, 'messages': messages,
                           'inferenceConfig': {'maxTokens': 256, 'temperature': 0.0}})
        assert BedrockLLMProvider(client).generate(request, GenerationConfig()).usage.total_tokens == 205
        stub.assert_no_pending_responses()


def test_estimated_preflight_skips_remote_count(setup):
    request, client, _ = setup
    provider = BedrockLLMProvider(client, preflight_strategy='estimated')
    result = provider.generate(request, GenerationConfig())
    client.count_tokens.assert_not_called()
    client.converse.assert_called_once()
    assert result.preflight_strategy == 'estimated'
    assert result.preflight_input_tokens > result.usage.input_tokens


@pytest.mark.parametrize('kwargs', [{'max_payload_bytes': 100}, {'max_input_tokens': 100}])
def test_estimated_limits(setup, kwargs):
    request, client, _ = setup
    provider = BedrockLLMProvider(client, preflight_strategy='estimated', **kwargs)
    with pytest.raises(GenerationError):
        provider.generate(request, GenerationConfig())
    client.count_tokens.assert_not_called()
    client.converse.assert_not_called()


def test_exact_error_does_not_fallback(setup):
    from botocore.exceptions import ClientError
    request, client, provider = setup
    client.count_tokens.side_effect = ClientError({'Error': {'Code': 'ValidationException', 'Message': 'private detail'}, 'ResponseMetadata': {'HTTPStatusCode': 400}}, 'CountTokens')
    with pytest.raises(GenerationError) as err:
        provider.generate(request, GenerationConfig())
    assert err.value.provider_error_code == 'ValidationException'
    assert err.value.http_status == 400
    assert err.value.operation == 'CountTokens'
    assert 'private detail' not in str(err.value)
    client.converse.assert_not_called()


def test_estimated_timeout_metadata(setup):
    request, client, _ = setup
    client.converse.side_effect = TimeoutError()
    with pytest.raises(GenerationError) as err:
        BedrockLLMProvider(client, preflight_strategy='estimated').generate(request, GenerationConfig())
    assert err.value.preflight_strategy == 'estimated'
    assert err.value.operation == 'Converse'
    assert err.value.potential_input_tokens > 0
    assert err.value.potential_output_tokens == 256
