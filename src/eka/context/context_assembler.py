import json
from collections.abc import Iterable

from eka.context.context_models import ContextBundle, Evidence, RankedCandidate, Source
from eka.context.token_budget import nonnegative
from eka.context.token_counter import TokenCounter, count_checked


def render(evidence: Evidence) -> str:
    # Alternative provenance stays in the application-side source map.
    source = evidence.sources[0]
    return json.dumps({"source_id": evidence.source_id,
                       "document_id": source.document_id,
                       "chunk_id": source.chunk_id,
                       "content": evidence.content}, ensure_ascii=False)


class ContextAssembler:
    def __init__(self, counter: TokenCounter):
        self._counter = counter

    def assemble(self, candidates: Iterable[RankedCandidate], *,
                 token_budget: int) -> ContextBundle:
        nonnegative(token_budget, "token_budget")
        identities = {}
        groups: dict[str, list[Source]] = {}
        total = 0
        # Validate every candidate before selection, even at budget zero.
        for rank, candidate in enumerate(candidates, 1):
            total += 1
            doc, chunk, content = candidate.document_id, candidate.chunk_id, candidate.content
            for value in (doc, chunk, content):
                if not isinstance(value, str):
                    raise TypeError("Candidate fields must be strings")
                if not value.strip():
                    raise ValueError("Empty candidate field")
            if chunk in identities:
                if identities[chunk] != (doc, content):
                    raise ValueError("Conflicting chunk identity")
                continue
            identities[chunk] = (doc, content)
            groups.setdefault(content, []).append(Source(doc, chunk, rank))
        selected = []
        blocks = []
        skipped = 0
        used = count_checked(self._counter, "")
        if used != 0:
            raise ValueError("Counter must count empty text as zero")
        for content, sources in groups.items():
            item = Evidence(f"S{len(selected)+1}", content, tuple(sources))
            block = render(item)
            proposed = "\n\n".join([*blocks, block])
            count = count_checked(self._counter, proposed)
            if count > token_budget:
                skipped += 1
                continue
            selected.append(item)
            blocks.append(block)
            used = count
        return ContextBundle("\n\n".join(blocks), tuple(selected), used,
                             token_budget, total - len(groups), skipped, total)
