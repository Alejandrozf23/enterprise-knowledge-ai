from dataclasses import dataclass
from decimal import Decimal

from eka.context.context_models import Source
from eka.generation.generation_models import GenerationConfig, TokenUsage
from eka.prompting.prompt_models import AnswerStatus


@dataclass(frozen=True, slots=True)
class RAGConfig:
    candidate_k: int = 10
    final_top_k: int = 5
    evidence_budget: int = 96
    context_window: int = 128000
    safety_margin: int = 128
    generation: GenerationConfig = GenerationConfig()

    def __post_init__(self):
        for name in ('candidate_k', 'final_top_k', 'evidence_budget', 'context_window', 'safety_margin'):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(name)
            if value < (1 if name in ('candidate_k', 'final_top_k', 'context_window') else 0):
                raise ValueError(name)
        if not isinstance(self.generation, GenerationConfig):
            raise TypeError('generation')
        if self.candidate_k > 100:
            raise ValueError('candidate_k exceeds supported search depth')
        if self.final_top_k > self.candidate_k:
            raise ValueError('final_top_k exceeds candidate_k')
        if self.evidence_budget + self.generation.max_output_tokens + self.safety_margin >= self.context_window:
            raise ValueError('invalid reservations')


@dataclass(frozen=True, slots=True)
class RAGTelemetry:
    stages_ms: tuple[tuple[str, float], ...]
    total_latency_ms: float
    candidate_count: int
    selected_evidence_count: int
    generation_calls: int  # logical provider invocations, not billed HTTP calls
    usage: TokenUsage | None = None
    estimated_cost_usd: Decimal | None = None
    potential_cost_usd: Decimal | None = None


@dataclass(frozen=True, slots=True)
class RAGResult:
    request_id: str
    status: AnswerStatus
    answer: str | None
    citations: tuple[str, ...]
    sources: tuple[tuple[str, tuple[Source, ...]], ...]
    abstention_reason: str | None
    telemetry: RAGTelemetry
    request_digest: str | None = None
    template_digest: str | None = None
    model_id: str | None = None
    preflight_strategy: str | None = None


class RAGExecutionError(RuntimeError):
    """Technical failure with safe diagnostics; never a semantic abstention."""
    def __init__(self, request_id, stage, code, telemetry):
        super().__init__(f'{stage}: {code}')
        self.request_id = request_id
        self.stage = stage
        self.code = code
        self.telemetry = telemetry
