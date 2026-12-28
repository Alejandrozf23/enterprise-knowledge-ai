import copy
import math

import pytest

from eka.retrieval.rank_fusion import reciprocal_rank_fusion

RANKINGS = {"bm25": ["A", "B", "C"], "dense": ["B", "A", "D"]}


def test_standard_rrf_and_deterministic_ties():
    hits = reciprocal_rank_fusion(RANKINGS)
    assert [cid for cid, _ in hits] == ["A", "B", "C", "D"]
    assert [score for _, score in hits] == pytest.approx([
        1/61 + 1/62, 1/61 + 1/62, 1/63, 1/63
    ])
    assert reciprocal_rank_fusion(dict(reversed(list(RANKINGS.items())))) == hits


def test_weighted_rrf():
    hits = reciprocal_rank_fusion(RANKINGS, weights={"bm25": .3, "dense": .7})
    assert [cid for cid, _ in hits] == ["B", "A", "D", "C"]
    assert hits[0][1] == pytest.approx(.3/62 + .7/61)


def test_weight_zero_excludes_unique_candidates():
    assert reciprocal_rank_fusion(RANKINGS, weights={"bm25": 1, "dense": 0}) == [
        ("A", 1/61), ("B", 1/62), ("C", 1/63)
    ]


def test_unscaled_weights_and_k():
    hits = reciprocal_rank_fusion({"one": ("A", "B")}, k=10, weights={"one": 2})
    assert hits == [("A", 2/11), ("B", 2/12)]


def test_top_k_and_no_mutation():
    rankings = copy.deepcopy(RANKINGS)
    weights = {"bm25": .7, "dense": .3}
    before = dict(weights)
    assert reciprocal_rank_fusion(rankings, weights=weights, top_k=1)[0][0] == "A"
    assert rankings == RANKINGS and weights == before


@pytest.mark.parametrize("rankings", [{}, {"a": []}, {"a": (), "b": []}])
def test_empty_rankings(rankings):
    assert reciprocal_rank_fusion(rankings) == []


def test_empty_explicit_weights():
    assert reciprocal_rank_fusion({}, weights={}) == []


@pytest.mark.parametrize("rankings,error", [
    ([], TypeError), ({1: []}, TypeError), ({"": []}, ValueError),
    ({" ": []}, ValueError), ({"a": "AB"}, TypeError),
    ({"a": {"A"}}, TypeError), ({"a": [1]}, TypeError),
    ({"a": [""]}, ValueError), ({"a": [" "]}, ValueError),
    ({"a": ["A", "A"]}, ValueError),
])
def test_invalid_rankings(rankings, error):
    with pytest.raises(error):
        reciprocal_rank_fusion(rankings)


@pytest.mark.parametrize("name,value,error", [
    ("k", True, TypeError), ("k", 1.5, TypeError), ("k", 0, ValueError),
    ("k", -1, ValueError), ("k", 10**400, ValueError),
    ("top_k", True, TypeError), ("top_k", 1.0, TypeError),
    ("top_k", 0, ValueError), ("top_k", -1, ValueError),
])
def test_invalid_limits(name, value, error):
    with pytest.raises(error):
        reciprocal_rank_fusion(RANKINGS, **{name: value})


@pytest.mark.parametrize("weights,error", [
    ([], TypeError), ({"bm25": 1}, ValueError),
    ({"bm25": 1, "dense": 1, "extra": 1}, ValueError),
    ({"bm25": 0, "dense": 0}, ValueError),
    ({"bm25": True, "dense": 1}, TypeError),
    ({"bm25": "1", "dense": 1}, TypeError),
    ({"bm25": -1, "dense": 1}, ValueError),
    ({"bm25": math.nan, "dense": 1}, ValueError),
    ({"bm25": math.inf, "dense": 1}, ValueError),
    ({"bm25": -math.inf, "dense": 1}, ValueError),
    ({"bm25": 10**400, "dense": 1}, ValueError),
    ({1: 1, "dense": 1}, TypeError),
    ({" ": 1, "dense": 1}, ValueError),
])
def test_invalid_weights(weights, error):
    with pytest.raises(error):
        reciprocal_rank_fusion(RANKINGS, weights=weights)


def test_disabled_ranking_still_validated():
    with pytest.raises(ValueError, match="Duplicate"):
        reciprocal_rank_fusion({"a": ["X"], "b": ["Y", "Y"]}, weights={"a": 1, "b": 0})


def test_score_overflow_is_explicit():
    rankings = {name: ["A"] for name in ("x", "y", "z")}
    with pytest.raises(ValueError, match="range"):
        reciprocal_rank_fusion(rankings, k=1, weights={name: 1.7e308 for name in rankings})
