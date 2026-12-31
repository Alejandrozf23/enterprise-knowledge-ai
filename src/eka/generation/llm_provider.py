from abc import ABC, abstractmethod

from eka.generation.generation_errors import GenerationError
from eka.generation.generation_models import GenerationConfig, GenerationResult, ValidatedGeneration
from eka.prompting.prompt_models import PromptRequest
from eka.prompting.response_contract import validate_generated_answer


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, request: PromptRequest, config: GenerationConfig) -> GenerationResult:
        ...


def generate_answer(provider: LLMProvider, request: PromptRequest,
                    config: GenerationConfig) -> ValidatedGeneration:
    result = provider.generate(request, config)
    try:
        if result.stop_reason != 'end_turn' or result.request_digest != request.request_digest:
            raise ValueError('Unexpected generation identity or stop reason')
        answer = validate_generated_answer(result.text, request.allowed_sources)
    except (ValueError, TypeError) as exc:
        raise GenerationError('answer_contract_violation', usage=result.usage,
                              stop_reason=result.stop_reason, request_id=result.request_id,
                              preflight_strategy=result.preflight_strategy) from exc
    return ValidatedGeneration(result, answer)
