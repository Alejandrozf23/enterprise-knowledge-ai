from dataclasses import dataclass
from math import isfinite

from eka.prompting.prompt_models import GeneratedAnswer


def nonnegative_int(value, name):
    if type(value) is not int:
        raise TypeError(f'{name} must be an integer')
    if value < 0:
        raise ValueError(f'{name} must be nonnegative')


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int
    total_tokens: int

    def __post_init__(self):
        for name in ('input_tokens', 'output_tokens', 'total_tokens'):
            nonnegative_int(getattr(self, name), name)
        if self.input_tokens + self.output_tokens != self.total_tokens:
            raise ValueError('Inconsistent token usage (uncached inference only)')


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    max_output_tokens: int = 256
    temperature: float = 0.0

    def __post_init__(self):
        nonnegative_int(self.max_output_tokens, 'max_output_tokens')
        if not self.max_output_tokens:
            raise ValueError('Output limit must be positive')
        if type(self.temperature) not in (int, float):
            raise TypeError('temperature must be numeric')
        if not isfinite(self.temperature) or not 0 <= self.temperature <= 1:
            raise ValueError('temperature must be in [0, 1]')


@dataclass(frozen=True, slots=True)
class GenerationResult:
    model_id: str
    request_digest: str
    text: str
    stop_reason: str
    usage: TokenUsage
    latency_ms: int
    request_id: str | None
    preflight_input_tokens: int
    preflight_strategy: str = "exact"


@dataclass(frozen=True, slots=True)
class ValidatedGeneration:
    result: GenerationResult
    answer: GeneratedAnswer
