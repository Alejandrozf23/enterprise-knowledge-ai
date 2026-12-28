import math
from dataclasses import dataclass
from typing import Mapping

from eka.retrieval.lexical_index import InvertedIndex, tokenize


@dataclass(frozen=True)
class RankedSearchHit:
    document_id: str
    content: str
    score: float


def _validate_counts(n: int, df: int) -> None:
    if type(n) is not int or type(df) is not int:
        raise TypeError("n and df must be integers, not booleans")

    if not 0 <= df <= n:
        raise ValueError("n and df must satisfy 0 <= df <= n")


def smooth_idf(n: int, df: int) -> float:
    _validate_counts(n, df)
    return math.log((1 + n) / (1 + df)) + 1.0


def bm25_idf(n: int, df: int) -> float:
    _validate_counts(n, df)
    return math.log1p((n - df + 0.5) / (df + 0.5))


def _validate_top_k(top_k: int) -> None:
    if type(top_k) is not int:
        raise TypeError("top_k must be an integer, not a boolean")

    if top_k <= 0:
        raise ValueError("top_k must be positive")


def _validate_number(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, not a boolean")

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


class RankedLexicalIndex:
    def __init__(self, documents: Mapping[str, str]):
        self._documents = dict(documents)
        self._index = InvertedIndex(self._documents)
        self._lengths = {
            document_id: len(tokenize(content))
            for document_id, content in self._documents.items()
        }
        self._n = len(self._documents)
        self._avgdl = (
            sum(self._lengths.values()) / self._n
            if self._n
            else 0.0
        )

    def _query_candidates(
        self,
        query: str,
    ) -> tuple[list[str], set[str]]:
        terms = []
        candidates = set()

        for term in sorted(set(tokenize(query))):
            postings = self._index.postings(term)
            if postings:
                terms.append(term)
                candidates.update(postings)

        return terms, candidates

    def search_tfidf(
        self,
        query: str,
        *,
        top_k: int = 5,
    ) -> list[RankedSearchHit]:
        _validate_top_k(top_k)
        terms, candidates = self._query_candidates(query)

        if not candidates:
            return []

        idfs = {
            term: smooth_idf(
                self._n,
                self._index.document_frequency(term),
            )
            for term in terms
        }

        hits = []

        for document_id in candidates:
            score = math.fsum(
                self._index.term_frequency(term, document_id) * idfs[term]
                for term in terms
            )
            hits.append(
                RankedSearchHit(
                    document_id=document_id,
                    content=self._documents[document_id],
                    score=score,
                )
            )

        return sorted(
            hits,
            key=lambda hit: (-hit.score, hit.document_id),
        )[:top_k]

    def search_bm25(
        self,
        query: str,
        *,
        top_k: int = 5,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> list[RankedSearchHit]:
        _validate_top_k(top_k)
        _validate_number(k1, "k1")
        _validate_number(b, "b")

        if k1 <= 0:
            raise ValueError("k1 must be strictly positive")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        terms, candidates = self._query_candidates(query)

        if not candidates or self._avgdl == 0:
            return []

        idfs = {
            term: bm25_idf(
                self._n,
                self._index.document_frequency(term),
            )
            for term in terms
        }

        hits = []

        for document_id in candidates:
            length_ratio = self._lengths[document_id] / self._avgdl
            length_factor = 1 - b + b * length_ratio
            contributions = []

            for term in terms:
                tf = self._index.term_frequency(term, document_id)
                if tf == 0:
                    continue

                saturation = (
                    tf * (k1 + 1)
                    / (tf + k1 * length_factor)
                )
                contributions.append(idfs[term] * saturation)

            hits.append(
                RankedSearchHit(
                    document_id=document_id,
                    content=self._documents[document_id],
                    score=math.fsum(contributions),
                )
            )

        return sorted(
            hits,
            key=lambda hit: (-hit.score, hit.document_id),
        )[:top_k]