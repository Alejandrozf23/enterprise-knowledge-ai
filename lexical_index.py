import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

TOKEN_PATTERN = re.compile(r"\w+(?::\w+)*")

def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    return TOKEN_PATTERN.findall(text.casefold())


@dataclass(frozen=True)
class LexicalSearchHit:
    document_id: str
    content: str
    score: int


class InvertedIndex:
    def __init__(self, documents: Mapping[str, str]):
        self._documents = dict(documents)
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)

        for document_id, content in self._documents.items():

            if not isinstance(document_id, str):
                raise TypeError("document_id must be a string")

            if not document_id.strip():
                raise ValueError("document_id must not be empty")

            frequencies = Counter(tokenize(content))

            for term, frequency in frequencies.items():
                self._postings[term][document_id] = frequency

        for document_id, content in self._documents.items():
            frequencies = Counter(tokenize(content))

            for term, frequency in frequencies.items():
                self._postings[term][document_id] = frequency

    def term_frequency(self, term: str, document_id: str) -> int:
        return self._postings.get(term.casefold(), {}).get(document_id, 0)

    def document_frequency(self, term: str) -> int:
        return len(self._postings.get(term.casefold(), {}))

    def postings(self, term: str) -> set[str]:
        return set(self._postings.get(term.casefold(), {}))

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        match_all: bool = False,
    ) -> list[LexicalSearchHit]:
        if type(top_k) is not int:
            raise TypeError("top_k must be an integer, not a boolean")
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if type(match_all) is not bool:
            raise TypeError("match_all must be a boolean")

        unique_terms = set(tokenize(query))
        if not unique_terms:
            return []

        posting_maps = [
            self._postings.get(term, {})
            for term in unique_terms
        ]

        if match_all:
            posting_maps.sort(key=len)

        if match_all:
            candidates = set(posting_maps[0])

            for posting_map in posting_maps[1:]:
                candidates.intersection_update(posting_map)
                if not candidates:
                    return []
        else:
            candidates = set()

            for posting_map in posting_maps:
                candidates.update(posting_map)

        hits = [
            LexicalSearchHit(
                document_id=document_id,
                content=self._documents[document_id],
                score=sum(
                    posting_map.get(document_id, 0)
                    for posting_map in posting_maps
                ),
            )
            for document_id in candidates
        ]

        return sorted(
            hits,
            key=lambda hit: (-hit.score, hit.document_id),
        )[:top_k]