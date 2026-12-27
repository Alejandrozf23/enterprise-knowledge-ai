from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Candidate:
    chunk_id: str
    content: str
    retrieval_score: float


@dataclass(frozen=True)
class RankedCandidate:
    chunk_id: str
    content: str
    retrieval_score: float
    reranker_score: float
    original_rank: int


def rerank(
    candidates,
    scores,
    *,
    top_k=5,
):
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    ranked = []
    seen = set()

    for rank, (candidate, score) in enumerate(
        zip(candidates, scores, strict=True),
        start=1,
    ):
        if candidate.chunk_id in seen:
            raise ValueError("Duplicate candidate")

        seen.add(candidate.chunk_id)

        if isinstance(score, bool):
            raise ValueError("Invalid score")

        score = float(score)

        if not isfinite(score):
            raise ValueError("Non-finite score")

        ranked.append(
            RankedCandidate(
                chunk_id=candidate.chunk_id,
                content=candidate.content,
                retrieval_score=candidate.retrieval_score,
                reranker_score=score,
                original_rank=rank,
            )
        )

    return sorted(
        ranked,
        key=lambda hit: (
            -hit.reranker_score,
            hit.original_rank,
            hit.chunk_id,
        ),
    )[:top_k]


def main():
    candidates = [
        Candidate(
            "D09",
            "HTTP 403 indicates forbidden access.",
            0.0325,
        ),
        Candidate(
            "D17",
            "HTTP 412 indicates a failed precondition.",
            0.0164,
        ),
        Candidate(
            "D13",
            "CloudWatch collects logs and metrics.",
            0.0158,
        ),
    ]

    scores = [-1.2, 4.8, -3.0]

    ranked = rerank(
        candidates,
        scores,
        top_k=2,
    )

    print("ORIGINAL RANKING")

    for rank, hit in enumerate(candidates, start=1):
        print(rank, hit.chunk_id, hit.retrieval_score)

    print("\nRERANKED")

    for rank, hit in enumerate(ranked, start=1):
        print(
            rank,
            hit.chunk_id,
            hit.reranker_score,
            "previous_rank=",
            hit.original_rank,
        )

    assert ranked[0].chunk_id == "D17"
    assert ranked[0].original_rank == 2
    assert ranked[1].chunk_id == "D09"
    assert candidates[0].chunk_id == "D09"
    assert len(ranked) == 2

    tied = rerank(
        candidates,
        [1.0, 1.0, 1.0],
        top_k=3,
    )

    assert [hit.chunk_id for hit in tied] == [
        "D09", "D17", "D13"
    ]

    assert rerank([], []) == []

    invalid_scores = [
        [1.0],
        [1.0, 2.0, 3.0, 4.0],
        [float("nan"), 1.0, 2.0],
        [1.0, float("inf"), 2.0],
        [True, 1.0, 2.0],
    ]

    for invalid in invalid_scores:
        try:
            rerank(candidates, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Invalid scores were accepted"
            )

    print("\nRERANKING LAB VALIDATION PASSED")


if __name__ == "__main__":
    main()