import pytest

from eka.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    hit_at_k,
    reciprocal_rank_at_k,
    dcg,
    ndcg_at_k,
)


RETRIEVED = ["B", "A", "C", "D"]
RELEVANT = {"A", "C", "E"}


def test_precision():
    assert precision_at_k(
        RETRIEVED, RELEVANT, 4
    ) == pytest.approx(0.5)


def test_recall():
    assert recall_at_k(
        RETRIEVED, RELEVANT, 4
    ) == pytest.approx(2 / 3)


def test_hit():
    assert hit_at_k(RETRIEVED, RELEVANT, 2) == 1


def test_no_hit():
    assert hit_at_k(RETRIEVED, RELEVANT, 1) == 0


def test_reciprocal_rank():
    assert reciprocal_rank_at_k(
        RETRIEVED, RELEVANT, 4
    ) == 0.5


def test_reciprocal_rank_without_hit():
    assert reciprocal_rank_at_k(
        RETRIEVED, RELEVANT, 1
    ) == 0.0


def test_precision_with_fewer_results():
    assert precision_at_k(
        ["A"], {"A"}, 5
    ) == pytest.approx(0.2)


def test_recall_without_relevant_documents():
    assert recall_at_k(["A"], set(), 5) == 0.0


@pytest.mark.parametrize(
    "metric",
    [
        precision_at_k,
        recall_at_k,
        hit_at_k,
        reciprocal_rank_at_k,
    ],
)
def test_empty_retrieval(metric):
    assert metric([], {"A"}, 5) == 0


def test_perfect_ndcg():
    assert ndcg_at_k(
        ["A", "B", "C"],
        {"A": 3, "B": 2, "C": 1},
        3,
    ) == pytest.approx(1.0)


def test_ndcg_penalizes_bad_order():
    relevance = {"A": 3, "B": 1}

    assert ndcg_at_k(
        ["B", "A"], relevance, 2
    ) < ndcg_at_k(
        ["A", "B"], relevance, 2
    )


def test_empty_ndcg():
    assert ndcg_at_k([], {"A": 3}, 5) == 0


def test_zero_ideal_ndcg():
    assert ndcg_at_k(["A"], {"A": 0}, 5) == 0


def test_dcg_single_grade():
    assert dcg([3]) == pytest.approx(7.0)


@pytest.mark.parametrize("grade", [-1, 4, True, 1.5])
def test_invalid_grade(grade):
    with pytest.raises(ValueError):
        dcg([grade])


@pytest.mark.parametrize("k", [True, 1.5, None])
def test_invalid_k_type(k):
    with pytest.raises(TypeError):
        precision_at_k([], set(), k)


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k_value(k):
    with pytest.raises(ValueError):
        precision_at_k([], set(), k)


def test_duplicate_retrieved_documents():
    with pytest.raises(ValueError):
        recall_at_k(["A", "A"], {"A"}, 2)


def test_duplicate_ndcg_documents():
    with pytest.raises(ValueError):
        ndcg_at_k(["A", "A"], {"A": 3}, 2)


def test_invalid_relevance_grade():
    with pytest.raises(ValueError):
        ndcg_at_k(["A"], {"A": 4}, 1)