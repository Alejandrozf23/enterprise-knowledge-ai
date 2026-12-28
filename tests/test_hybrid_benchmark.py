import pytest

from eka.retrieval.retrieval_models import RetrievalHit
from scripts.evaluate_hybrid_retrieval import (
    build_benchmark_fixture, build_experiments, evaluate_search, summarize, validate_queries,
)

DOCUMENTS = {"D01": "Amazon S3 stores objects.", "D02": "IAM manages permissions."}
QUERIES = [{"query_id": "Q1", "query": "objects", "category": "lexical", "relevance": {"D01": 3}}]


def test_fixture_uses_real_artifact_and_stable_labels():
    artifact, catalog, labels = build_benchmark_fixture(DOCUMENTS)
    assert artifact["schema_version"] == 1
    assert len(catalog) == 2 and set(labels.values()) == set(DOCUMENTS)
    assert all(meta.content == DOCUMENTS[labels[cid]] for cid, meta in catalog.items())
    assert all(cid != meta.document_id for cid, meta in catalog.items())
    assert build_benchmark_fixture(DOCUMENTS) == (artifact, catalog, labels)


@pytest.mark.parametrize("docs", [{}, {"D1": "  leading"}, {"D1": "two  spaces"},
                                  {"D1": " ".join(["word"]*101)},
                                  {"D1": "one", "d1": "two"}])
def test_fixture_rejects_silent_corpus_changes(docs):
    with pytest.raises(ValueError):
        build_benchmark_fixture(docs)


def test_queries_validate_relevance_and_ids():
    validate_queries(QUERIES, DOCUMENTS)
    with pytest.raises(ValueError):
        validate_queries(QUERIES * 2, DOCUMENTS)
    with pytest.raises(ValueError):
        validate_queries([{**QUERIES[0], "relevance": {"missing": 3}}], DOCUMENTS)
    with pytest.raises(ValueError):
        validate_queries([{**QUERIES[0], "relevance": {"D01": True}}], DOCUMENTS)


def test_metrics_use_dataset_labels_not_chunk_or_parent_ids():
    def search(query, *, top_k):
        assert query == "objects" and top_k == 5
        return [RetrievalHit("hash-a", "parent-a", DOCUMENTS["D01"], 2, "bm25")]
    result = evaluate_search(search, {"hash-a": "D01"}, QUERIES)
    overall = result["overall"]
    assert overall["precision"] == .2
    assert overall["recall"] == overall["mrr"] == overall["ndcg"] == overall["hit_rate"] == 1
    assert result["results"][0]["retrieved"][0]["label"] == "D01"
    assert overall["latency_p95_ms"] >= 0


def test_nearest_rank_p95_and_median():
    metrics = {"precision": 0., "recall": 0., "hit_rate": 0., "mrr": 0., "ndcg": 0.}
    result = summarize([{**metrics, "latency_ms": x} for x in range(1, 21)])
    assert result["latency_p50_ms"] == 10.5
    assert result["latency_p95_ms"] == 19


def test_seven_experiments_have_consistent_output_contract():
    class Fake:
        def __init__(self, name):
            self.name = name
        def search(self, query, *, top_k):
            return [RetrievalHit("hash-a", "parent-a", DOCUMENTS["D01"], 1., self.name)]
    experiments = build_experiments(Fake("bm25"), Fake("fts"), Fake("dense"))
    assert len(experiments) == 7
    for name, (search, config) in experiments.items():
        result = evaluate_search(search, {"hash-a": "D01"}, QUERIES)
        assert result["overall"]["recall"] == 1
        details = result["results"][0]["retrieved"][0]
        if "rrf" in name or "weighted" in name:
            assert len(details["contributions"]) == 2
            assert config["candidate_k"] == 10
