import pytest
from eka.evaluation.ann_benchmark import index_names, summarize

def test_nested_index_plan():
    plan = {"Node Type": "Limit", "Plans": [
        {"Node Type": "Index Scan", "Index Name": "bench_hnsw"}]}
    assert index_names(plan) == ["bench_hnsw"]

def test_exact_plan():
    assert index_names({"Plans": [{"Node Type": "Seq Scan"}]}) == []

def test_summary():
    result = summarize([1,2,3,4,5])
    assert result == {"sample_count": 5, "p50_ms": 3, "p95_ms": 5,
                      "p99_ms": 5, "mean_ms": 3}
