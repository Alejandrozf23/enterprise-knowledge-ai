"""Immutable, provider-independent evaluation inputs and predictions."""
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


class Relation(StrEnum):
    ENTAILMENT = 'entailment'
    NEUTRAL = 'neutral'
    CONTRADICTION = 'contradiction'


def text_required(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('nonempty text required')


@dataclass(frozen=True, slots=True)
class NLIPair:
    premise: str
    hypothesis: str

    def __post_init__(self):
        text_required(self.premise)
        text_required(self.hypothesis)


@dataclass(frozen=True, slots=True)
class NLIPrediction:
    entailment: float
    neutral: float
    contradiction: float

    def __post_init__(self):
        values = self.probabilities
        if any(type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError('invalid probabilities')
        if abs(sum(values) - 1) > 1e-6:
            raise ValueError('probabilities must sum to one')

    @property
    def probabilities(self):
        return (self.entailment, self.neutral, self.contradiction)

    @property
    def relation(self):
        return tuple(Relation)[max(range(3), key=self.probabilities.__getitem__)]


@dataclass(frozen=True, slots=True)
class Claim:
    text: str
    citations: tuple[str, ...] = ()

    def __post_init__(self):
        text_required(self.text)
        if not isinstance(self.citations, tuple):
            raise TypeError('citations must be tuple')
        for sid in self.citations:
            text_required(sid)
        if len(set(self.citations)) != len(self.citations):
            raise ValueError('duplicate citations')


@dataclass(frozen=True, slots=True)
class ClaimAssessment:
    claim: Claim
    relation: Relation
    sources: tuple[tuple[str, NLIPrediction], ...]

    @property
    def valid_citations(self):
        return tuple(s for s in self.claim.citations if s in dict(self.sources))

    @property
    def correct_citations(self):
        return tuple(s for s, p in self.sources if s in self.claim.citations and p.relation == Relation.ENTAILMENT)
