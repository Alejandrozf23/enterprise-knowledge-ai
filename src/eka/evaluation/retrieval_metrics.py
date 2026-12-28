import math

from collections.abc import Mapping, Sequence


def _validate_k(k: int) -> None:
    if type(k) is not int:
        raise TypeError("k must be an integer")

    if k <= 0:
        raise ValueError("k must be positive")


def _top_k(
    retrieved: Sequence[str],
    k: int,
) -> list[str]:

    _validate_k(k)

    results = list(retrieved[:k])

    if len(results) != len(set(results)):
        raise ValueError("duplicate document identifiers")

    return results


def precision_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int,
) -> float:

    results = _top_k(retrieved, k)

    return sum(
        document_id in relevant
        for document_id in results
    ) / k


def recall_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int,
) -> float:

    results = _top_k(retrieved, k)

    if not relevant:
        return 0.0

    return sum(
        document_id in relevant
        for document_id in results
    ) / len(relevant)


def hit_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int,
) -> int:

    results = _top_k(retrieved, k)

    return int(any(
        document_id in relevant
        for document_id in results
    ))


def reciprocal_rank_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int,
) -> float:

    results = _top_k(retrieved, k)

    for rank, document_id in enumerate(results, start=1):
        if document_id in relevant:
            return 1.0 / rank

    return 0.0


def dcg(grades: Sequence[int]) -> float:

    for grade in grades:
        if type(grade) is not int or not 0 <= grade <= 3:
            raise ValueError("grades must be integers from 0 to 3")

    return math.fsum(
        (2 ** grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )


def ndcg_at_k(
    retrieved: Sequence[str],
    relevance: Mapping[str, int],
    k: int,
) -> float:

    results = _top_k(retrieved, k)

    ideal_grades = sorted(
        relevance.values(),
        reverse=True,
    )

    for grade in ideal_grades:
        if type(grade) is not int or not 0 <= grade <= 3:
            raise ValueError("invalid relevance grade")

    actual_grades = [
        relevance.get(document_id, 0)
        for document_id in results
    ]

    ideal = dcg(ideal_grades[:k])

    if ideal == 0:
        return 0.0

    return dcg(actual_grades) / ideal