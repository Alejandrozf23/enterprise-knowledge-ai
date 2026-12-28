import math
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from eka.embeddings.embedding_repository import ModelSpec, SearchHit
from eka.retrieval.hybrid_retriever import HybridRetriever, fuse_hits
from eka.retrieval.lexical_ranking import RankedSearchHit
from eka.retrieval.retrieval_adapters import DenseRetrieverAdapter, LexicalRetrieverAdapter
from eka.retrieval.retrieval_models import ChunkMetadata, RetrievalHit

CATALOG = {
    "A": ChunkMetadata("A", "doc-1", "Amazon S3 stores objects."),
    "B": ChunkMetadata("B", "doc-1", "Lambda executes functions."),
    "C": ChunkMetadata("C", "doc-2", "IAM manages permissions."),
}
MODEL = ModelSpec("fixture:v1:2", "synthetic", 2, True)


def hit(cid, name, score=1.0):
    meta = CATALOG[cid]
    return RetrievalHit(cid, meta.document_id, meta.content, score, name)


class FakeRetriever:
    def __init__(self, hits=(), error=None):
        self.hits = list(hits)
        self.calls = []
        self.error = error

    def search(self, query, *, top_k=5):
        self.calls.append((query, top_k))
        if self.error:
            raise self.error
        return self.hits[:top_k]


class FakeProvider:
    model_id = MODEL.model_id
    dimensions = MODEL.dimensions

    def __init__(self, vectors=None):
        self.vectors = [[1., 0.]] if vectors is None else vectors
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return self.vectors


class FakeVectorRepository:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, model, vector, top_k=5, *, chunk_ids=None):
        self.calls.append((model, tuple(vector), top_k, tuple(chunk_ids)))
        return self.hits


class FakeFTS:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, query, *, top_k=5, ranking="rank", chunk_ids=None):
        self.calls.append((query, top_k, ranking, tuple(chunk_ids)))
        return self.hits


def vector_hit(cid="A", *, doc_id=None, content=None, similarity=.8):
    meta = CATALOG[cid]
    return SearchHit(cid, doc_id if doc_id is not None else meta.document_id, "title",
                     content if content is not None else meta.content, similarity)


def test_fusion_keeps_chunk_identity_and_provenance():
    result = fuse_hits({"bm25": [hit("A", "bm25", 20), hit("B", "bm25", 4)],
                        "dense": [hit("B", "dense", .9), hit("A", "dense", -.1)]})
    assert [h.chunk_id for h in result] == ["A", "B"]
    assert result[0].document_id == result[1].document_id == "doc-1"
    assert result[0].score == pytest.approx(1/61 + 1/62)
    contributions = result[0].contributions
    assert [(c.retriever, c.rank, c.original_score) for c in contributions] == [
        ("bm25", 1, 20), ("dense", 2, -.1)
    ]
    assert math.fsum(c.rrf_score for c in contributions) == result[0].score
    with pytest.raises(FrozenInstanceError):
        result[0].score = 1.0


def test_weighted_fusion_and_provenance_order():
    rankings = {"dense": [hit("B", "dense"), hit("A", "dense")],
                "bm25": [hit("A", "bm25"), hit("B", "bm25")]}
    result = fuse_hits(rankings, weights={"bm25": .7, "dense": .3})
    assert [h.chunk_id for h in result] == ["A", "B"]
    assert [(c.retriever, c.weight) for c in result[0].contributions] == [
        ("bm25", .7), ("dense", .3)
    ]
    assert fuse_hits(dict(reversed(list(rankings.items()))),
                     weights={"bm25": .7, "dense": .3}) == result


def test_fusion_does_not_use_raw_scores():
    a = fuse_hits({"bm25": [hit("A", "bm25", 10000)], "dense": [hit("B", "dense", -1)]})
    b = fuse_hits({"bm25": [hit("A", "bm25", .001)], "dense": [hit("B", "dense", 1)]})
    assert [(h.chunk_id, h.score) for h in a] == [(h.chunk_id, h.score) for h in b]


@pytest.mark.parametrize("conflict", [
    RetrievalHit("A", "wrong", CATALOG["A"].content, 1, "dense"),
    RetrievalHit("A", "doc-1", "different content", 1, "dense"),
])
def test_fusion_rejects_conflicting_metadata(conflict):
    with pytest.raises(ValueError, match="conflicting metadata"):
        fuse_hits({"bm25": [hit("A", "bm25")], "dense": [conflict]})


def test_fusion_rejects_duplicate_and_wrong_source():
    with pytest.raises(ValueError, match="Duplicate"):
        fuse_hits({"bm25": [hit("A", "bm25"), hit("A", "bm25")]})
    with pytest.raises(ValueError, match="retriever identity"):
        fuse_hits({"bm25": [hit("A", "dense")]})


def test_fusion_rejects_invalid_result_type():
    with pytest.raises(TypeError):
        fuse_hits({"bm25": [object()]})


@pytest.mark.parametrize("rankings", [{}, {"bm25": [], "dense": []}])
def test_fusion_empty(rankings):
    assert fuse_hits(rankings) == []


def test_fusion_zero_weight_provenance():
    result = fuse_hits({"bm25": [hit("A", "bm25")], "dense": [hit("C", "dense")]},
                       weights={"bm25": 1, "dense": 0})
    assert [h.chunk_id for h in result] == ["A"]
    assert [c.retriever for c in result[0].contributions] == ["bm25"]


@pytest.mark.parametrize("score,error", [(True, TypeError), ("1", TypeError),
                                         (math.nan, ValueError), (math.inf, ValueError)])
def test_hit_rejects_invalid_scores(score, error):
    with pytest.raises(error):
        hit("A", "bm25", score)


def test_hybrid_candidate_depth_and_final_limit():
    bm25 = FakeRetriever([hit("A", "bm25"), hit("B", "bm25")])
    dense = FakeRetriever([hit("B", "dense"), hit("C", "dense")])
    engine = HybridRetriever({"bm25": bm25, "dense": dense}, candidate_k=2)
    result = engine.search("query", top_k=1)
    assert [h.chunk_id for h in result] == ["B"]
    assert bm25.calls == dense.calls == [("query", 2)]
    assert len(engine.search("query", top_k=3)) == 3  # union can exceed per-source k


def test_hybrid_strict_failure():
    bm25 = FakeRetriever([hit("A", "bm25")])
    dense = FakeRetriever(error=TimeoutError("provider unavailable"))
    with pytest.raises(TimeoutError, match="unavailable"):
        HybridRetriever({"bm25": bm25, "dense": dense}).search("query")


def test_hybrid_disabled_retriever_never_invoked():
    bm25 = FakeRetriever([hit("A", "bm25")])
    dense = FakeRetriever(error=AssertionError("must not be invoked"))
    weights = {"bm25": 1, "dense": 0}
    engine = HybridRetriever({"bm25": bm25, "dense": dense}, weights=weights)
    weights["dense"] = 1  # defensive copy
    assert [h.chunk_id for h in engine.search("query")] == ["A"]
    assert dense.calls == []


def test_hybrid_blank_and_invalid_config_do_not_call_retrievers():
    bm25 = FakeRetriever([hit("A", "bm25")])
    engine = HybridRetriever({"bm25": bm25})
    assert engine.search("  ") == []
    with pytest.raises(TypeError):
        engine.search("query", top_k=True)
    with pytest.raises(ValueError):
        HybridRetriever({"bm25": bm25}, candidate_k=101)
    with pytest.raises(ValueError):
        HybridRetriever({"bm25": bm25}, weights={"bm25": 0})
    with pytest.raises(TypeError):
        engine.search(None)
    assert bm25.calls == []


def test_hybrid_rejects_overreturn():
    broken = SimpleNamespace(search=lambda query, top_k: [hit("A", "bm25"), hit("B", "bm25")])
    with pytest.raises(ValueError, match="candidate limit"):
        HybridRetriever({"bm25": broken}, candidate_k=1).search("query")


def test_hybrid_rejects_missing_retriever():
    with pytest.raises(ValueError):
        HybridRetriever({})
    with pytest.raises(TypeError):
        HybridRetriever({"bm25": object()})


def test_bm25_reuses_existing_index_and_real_document_identity():
    adapter = LexicalRetrieverAdapter.from_bm25(CATALOG)
    hits = adapter.search("objects", top_k=2)
    assert [(h.chunk_id, h.document_id, h.retriever) for h in hits] == [("A", "doc-1", "bm25")]


def test_fts_scope_and_legacy_identifier_mapping():
    repo = FakeFTS([RankedSearchHit("A", CATALOG["A"].content, .25)])
    adapter = LexicalRetrieverAdapter.from_postgres_fts(repo, CATALOG, ranking="rank_cd")
    result = adapter.search("objects", top_k=2)
    assert repo.calls == [("objects", 2, "rank_cd", ("A", "B", "C"))]
    assert result == [hit("A", "fts", .25)]


def test_fts_out_of_scope_or_conflicting_content_is_rejected():
    repo = FakeFTS([RankedSearchHit("C", CATALOG["C"].content, .25)])
    with pytest.raises(ValueError, match="outside its scope"):
        LexicalRetrieverAdapter.from_postgres_fts(repo, {"A": CATALOG["A"]}).search("query")
    repo = FakeFTS([RankedSearchHit("A", "wrong text", .25)])
    with pytest.raises(ValueError, match="conflicting chunk content"):
        LexicalRetrieverAdapter.from_postgres_fts(repo, CATALOG).search("query")


def test_dense_adapter_checks_model_and_passes_scope():
    provider = FakeProvider()
    repo = FakeVectorRepository([vector_hit(similarity=-.2)])
    adapter = DenseRetrieverAdapter(provider, repo, MODEL, CATALOG)
    assert adapter.search("query", top_k=3) == [hit("A", "dense", -.2)]
    assert provider.calls == [["query"]]
    assert repo.calls == [(MODEL, (1., 0.), 3, ("A", "B", "C"))]


def test_dense_rejects_model_mismatch_before_inference():
    provider = FakeProvider()
    provider.model_id = "wrong-model"
    with pytest.raises(ValueError, match="provider/model mismatch"):
        DenseRetrieverAdapter(provider, FakeVectorRepository([]), MODEL, CATALOG)
    assert provider.calls == []


@pytest.mark.parametrize("vectors", [[], [[1., 0.], [0., 1.]], [[1.]], [[0., 0.]]])
def test_dense_invalid_vectors_do_not_query_database(vectors):
    repo = FakeVectorRepository([])
    with pytest.raises(ValueError):
        DenseRetrieverAdapter(FakeProvider(vectors), repo, MODEL, CATALOG).search("query")
    assert repo.calls == []


def test_dense_scope_and_identity_conflicts():
    with pytest.raises(ValueError, match="outside its scope"):
        DenseRetrieverAdapter(FakeProvider(), FakeVectorRepository([vector_hit("C")]),
                              MODEL, {"A": CATALOG["A"]}).search("query")
    with pytest.raises(ValueError, match="document identity"):
        DenseRetrieverAdapter(FakeProvider(), FakeVectorRepository([vector_hit(doc_id="wrong")]),
                              MODEL, CATALOG).search("query")


def test_empty_scopes_do_not_call_providers_or_repositories():
    provider = FakeProvider()
    vector_repo = FakeVectorRepository([])
    fts = FakeFTS([])
    assert DenseRetrieverAdapter(provider, vector_repo, MODEL, {}).search("query") == []
    assert LexicalRetrieverAdapter.from_postgres_fts(fts, {}).search("query") == []
    assert provider.calls == vector_repo.calls == fts.calls == []
