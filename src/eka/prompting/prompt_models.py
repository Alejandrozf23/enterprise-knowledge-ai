from dataclasses import dataclass
from enum import StrEnum

from eka.context.context_models import Source


class AnswerStatus(StrEnum):
    ANSWERED = 'ANSWERED'
    INSUFFICIENT_EVIDENCE = 'INSUFFICIENT_EVIDENCE'


@dataclass(frozen=True, slots=True)
class PromptMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class PromptRequest:
    version: str
    messages: tuple[PromptMessage, ...]
    provenance: tuple[tuple[str, tuple[Source, ...]], ...]
    estimated_input_tokens: int
    reserved_output_tokens: int
    context_window: int
    safety_margin: int
    counter_id: str
    template_digest: str
    request_digest: str

    @property
    def allowed_sources(self) -> tuple[str, ...]:
        return tuple(key for key, _ in self.provenance)


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    status: AnswerStatus
    answer: str | None
    citations: tuple[str, ...]
