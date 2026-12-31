from unittest.mock import Mock
import pytest
from eka.generation.generation_errors import GenerationError
from eka.generation.generation_models import GenerationConfig
from eka.generation.llm_provider import generate_answer
from eka.infrastructure.aws.bedrock_llm_provider import BedrockLLMProvider
from scripts.evaluate_llm_generation import FakeClient, CASES, evaluate, make_request


def test_offline_smoke():
    report = evaluate(FakeClient())
    assert report['passed'] and report['attempts_reserved'] == 5
    assert report['confirmed_estimated_cost_usd'] == '0.0000490'
    assert report['mode'] == 'simulated'
    assert not report['groundedness_evaluated']

@pytest.mark.parametrize('text', ['not JSON', '{"status":"ANSWERED","answer":"x","citations":["S9"]}'])
def test_contract_violation_preserves_usage(text):
    _, question, content, *_ = CASES[0]
    request = make_request(question, content)
    client = Mock(wraps=FakeClient())
    response = FakeClient().converse(messages=[{'content':[{'text':request.messages[1].content}]}])
    response['output']['message']['content'] = [{'text':text}]
    client.converse.return_value = response
    with pytest.raises(GenerationError, match='answer_contract_violation') as err:
        generate_answer(BedrockLLMProvider(client), request, GenerationConfig())
    assert err.value.usage.total_tokens == 205


@pytest.mark.parametrize('text', [
    '{"status":"answerable","answer":"Amazon S3 stores objects.","citations":["S1"]}',
    '{"status":"ANSWERED","answer":"Amazon S3 stores objects.","citations":[{"source_id":"S1"}]}',
])
def test_observed_live_contract_failures(text):
    request = make_request(CASES[0][1], CASES[0][2])
    client = Mock(wraps=FakeClient())
    response = FakeClient().converse(messages=[{'content':[{'text':request.messages[1].content}]}])
    response['output']['message']['content'] = [{'text':text}]
    client.converse.return_value = response
    with pytest.raises(GenerationError, match='answer_contract_violation') as err:
        generate_answer(BedrockLLMProvider(client, preflight_strategy='estimated'), request, GenerationConfig())
    assert err.value.usage.total_tokens == 205
    assert err.value.preflight_strategy == 'estimated'


def test_live_strategy_with_fake_transport():
    client = Mock(wraps=FakeClient())
    report = evaluate(client, live=True)
    assert report['passed']
    assert report['preflight_strategy'] == 'estimated'
    assert all(r['preflight_strategy'] == 'estimated' for r in report['results'])
    client.count_tokens.assert_not_called()
    assert client.converse.call_count == 5
