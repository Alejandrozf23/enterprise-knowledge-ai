from dataclasses import dataclass
from typing import Protocol


class RankedCandidate(Protocol):
    @property
    def chunk_id(self) -> str: ...
    @property
    def document_id(self) -> str: ...
    @property
    def content(self) -> str: ...


@dataclass(frozen=True)
class Source:
    document_id: str
    chunk_id: str
    retrieval_rank: int


@dataclass(frozen=True)
class Evidence:
    source_id: str
    content: str
    sources: tuple[Source, ...]


@dataclass(frozen=True)
class ContextBundle:
    context: str
    evidence: tuple[Evidence, ...]
    token_count: int
    token_budget: int
    duplicate_count: int
    budget_skipped_count: int
    candidate_count: int

    @property
    def status(self) -> str:
        if self.evidence:
            return "READY"
        return "NO_CANDIDATES" if not self.candidate_count else "NO_EVIDENCE_FITS"

    @property
    def source_map(self) -> dict[str, tuple[Source, ...]]:
        return {item.source_id: item.sources for item in self.evidence}
