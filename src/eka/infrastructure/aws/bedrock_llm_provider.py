from threading import Lock
import json
import re

from eka.generation.generation_errors import GenerationError
from eka.generation.generation_models import GenerationConfig, GenerationResult, TokenUsage, nonnegative_int
from eka.generation.llm_provider import LLMProvider
from eka.prompting.prompt_models import PromptRequest

MODEL_ID = 'amazon.nova-micro-v1:0'


def _diagnostic(exc, operation):
    # Do not copy provider messages, credentials or request payloads.
    response = getattr(exc, 'response', None)
    response = response if isinstance(response, dict) else {}
    error = response.get('Error', {})
    metadata = response.get('ResponseMetadata', {})
    code = error.get('Code') if isinstance(error, dict) else None
    status = metadata.get('HTTPStatusCode') if isinstance(metadata, dict) else None
    return dict(operation=operation,
                provider_error_code=code if isinstance(code, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,100}', code) else None,
                http_status=status if type(status) is int and 100 <= status <= 599 else None)


def _usage(response):
    data = response['usage']
    for key in ('cacheReadInputTokens', 'cacheWriteInputTokens'):
        if key in data:
            nonnegative_int(data[key], key)
            if data[key]:
                raise ValueError('Caching is outside the accounting contract')
    return TokenUsage(data['inputTokens'], data['outputTokens'], data['totalTokens'])


class BedrockLLMProvider(LLMProvider):
    def __init__(self, client, *, model_id=MODEL_ID, max_requests=5,
                 max_input_tokens=2048, max_output_tokens=256,
                 preflight_strategy="exact", max_payload_bytes=8192):
        for name, value in [('max_requests', max_requests), ('max_input_tokens', max_input_tokens),
                            ('max_output_tokens', max_output_tokens), ('max_payload_bytes', max_payload_bytes)]:
            nonnegative_int(value, name)
            if not value:
                raise ValueError(f'{name} must be positive')
        if model_id != MODEL_ID:
            raise ValueError('Only the validated Nova Micro profile is configured')
        if preflight_strategy not in ("exact", "estimated"):
            raise ValueError("Unknown preflight strategy")
        self._strategy = preflight_strategy
        self._max_payload_bytes = max_payload_bytes
        self._client = client
        self._model_id = model_id
        self._max_requests = max_requests
        self._max_input = max_input_tokens
        self._max_output = max_output_tokens
        self._attempts = 0
        self._lock = Lock()

    @property
    def attempts(self):
        with self._lock:
            return self._attempts

    def generate(self, request, config):
        if not isinstance(request, PromptRequest) or not isinstance(config, GenerationConfig):
            raise TypeError('Expected PromptRequest and GenerationConfig')
        if not request.allowed_sources:
            raise GenerationError('no_evidence')
        if tuple(m.role for m in request.messages) != ('system', 'user'):
            raise GenerationError('unsupported_message_roles')
        if any(not isinstance(m.content, str) or not m.content.strip() for m in request.messages):
            raise GenerationError('invalid_message_content')
        for name in ('reserved_output_tokens', 'context_window', 'safety_margin', 'estimated_input_tokens'):
            nonnegative_int(getattr(request, name), name)
        limit = config.max_output_tokens
        if limit > min(self._max_output, request.reserved_output_tokens, 10000):
            raise GenerationError('output_budget_exceeded')
        system = [{'text': request.messages[0].content}]
        messages = [{'role': 'user', 'content': [{'text': request.messages[1].content}]}]
        # Reserve a slot before any remote operation. Failed preflights consume a slot too.
        with self._lock:
            if self._attempts >= self._max_requests:
                raise GenerationError('request_budget_exhausted')
            self._attempts += 1
        if self._strategy == "estimated":
            # UTF-8 byte proxy plus framing allowance: deliberately conservative,
            # not a tokenizer or a guaranteed upper bound for Nova.
            payload = dict(modelId=self._model_id, system=system, messages=messages,
                           inferenceConfig={'maxTokens': limit, 'temperature': config.temperature})
            size = len(json.dumps(payload, ensure_ascii=True).encode('utf-8'))
            if size > self._max_payload_bytes:
                raise GenerationError('payload_budget_exceeded', preflight_strategy=self._strategy)
            count = max(request.estimated_input_tokens, size + 128)
        else:
            try:
                count = self._client.count_tokens(modelId=self._model_id,
                    input={'converse': {'system': system, 'messages': messages}})['inputTokens']
                nonnegative_int(count, 'inputTokens')
                if not count:
                    raise ValueError('Empty token count')
            except Exception as exc:
                raise GenerationError('token_preflight_failed', preflight_strategy=self._strategy,
                                      **_diagnostic(exc, 'CountTokens')) from exc
        if count > self._max_input or count + limit + request.safety_margin > min(request.context_window, 128000):
            raise GenerationError('input_budget_exceeded', preflight_strategy=self._strategy)
        try:
            response = self._client.converse(modelId=self._model_id, system=system, messages=messages,
                inferenceConfig={'maxTokens': limit, 'temperature': config.temperature})
        except Exception as exc:
            raise GenerationError('provider_call_failed', potential_input_tokens=count,
                                  potential_output_tokens=limit, preflight_strategy=self._strategy,
                                  **_diagnostic(exc, "Converse")) from exc
        usage = None
        reason = None
        request_id = None
        try:
            usage = _usage(response)  # Keep accounting even if content is rejected.
            metadata = response.get('ResponseMetadata', {})
            request_id = metadata.get('RequestId')
            reason = response['stopReason']
            if not isinstance(reason, str):
                raise ValueError('Invalid stop reason')
            if reason != 'end_turn':
                raise GenerationError('generation_stopped', usage=usage, stop_reason=reason,
                                      request_id=request_id, preflight_strategy=self._strategy)
            if usage.output_tokens > limit or usage.input_tokens > self._max_input or usage.input_tokens + limit + request.safety_margin > min(request.context_window, 128000):
                raise ValueError('Reported usage exceeded budget')
            message = response['output']['message']
            if message['role'] != 'assistant':
                raise ValueError('Unexpected role')
            blocks = message['content']
            if not isinstance(blocks, list) or not blocks or any(
                not isinstance(b, dict) or set(b) != {'text'} or not isinstance(b['text'], str) for b in blocks):
                raise ValueError('Invalid text blocks')
            text = ''.join(b['text'] for b in blocks)
            if not text.strip():
                raise ValueError('Empty generation')
            latency = response['metrics']['latencyMs']
            nonnegative_int(latency, 'latencyMs')
            return GenerationResult(self._model_id, request.request_digest, text, reason,
                                    usage, latency, request_id, count, self._strategy)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise GenerationError('invalid_provider_response', usage=usage, stop_reason=reason,
                                  request_id=request_id, potential_input_tokens=count if usage is None else 0,
                                  potential_output_tokens=limit if usage is None else 0,
                                  preflight_strategy=self._strategy) from exc
