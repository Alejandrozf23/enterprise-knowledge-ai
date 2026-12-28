import pytest
from dataclasses import FrozenInstanceError
from eka.retrieval.retrieval_models import FusedHit, RankContribution
from eka.reranking.reranking_models import RerankedHit
from eka.reranking.reranking_retriever import RerankingRetriever


def hit(cid):
    return FusedHit(cid, 'doc-'+cid, 'content '+cid, .03,
                    (RankContribution('fts', 1, 2., 1., .03),))


class Retriever:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []
    def search(self, query, *, top_k):
        self.calls.append((query, top_k))
        return self.hits[:top_k]


class Provider:
    model_id = 'fake:v1'
    def __init__(self, scores):
        self.scores = scores
        self.calls = []
    def score(self, query, documents):
        self.calls.append((query, documents))
        return self.scores


def test_search_preserves_provenance_and_order():
    candidates = [hit('A'), hit('B'), hit('C')]
    retriever = Retriever(candidates)
    provider = Provider([-2., 4., 4.])
    engine = RerankingRetriever(retriever, provider, candidate_k=3)
    result = engine.search('query', top_k=2)
    assert [h.chunk_id for h in result] == ['B', 'C']
    assert [h.original_rank for h in result] == [2, 3]
    assert result[0].candidate is candidates[1]
    assert result[0].candidate.contributions == candidates[1].contributions
    assert result[0].document_id == 'doc-B'
    assert result[0].retrieval_score == .03
    assert result[0].score == 4.
    assert result[0].reranker_model_id == 'fake:v1'
    assert retriever.calls == [('query', 3)]
    assert provider.calls == [('query', ['content A', 'content B', 'content C'])]
    assert [h.chunk_id for h in candidates] == ['A', 'B', 'C']
    with pytest.raises(FrozenInstanceError):
        result[0].original_rank = 8


@pytest.mark.parametrize('scores', [[1], [1,2,3], [float('nan'), 1], [float('inf'), 1], [-float('inf'), 1], [True, 1], ['1', 1], [10**1000, 1], None])
def test_invalid_scores(scores):
    engine = RerankingRetriever(Retriever([]), Provider(scores), candidate_k=2)
    with pytest.raises((TypeError, ValueError)):
        engine.rerank('q', [hit('A'),hit('B')], top_k=2)


@pytest.mark.parametrize('limit', [0, -1, True, 101, 2.0, 4])
def test_invalid_limits(limit):
    engine = RerankingRetriever(Retriever([]), Provider([]), candidate_k=3)
    with pytest.raises((ValueError, TypeError)):
        engine.search('q', top_k=limit)


def test_empty_and_blank_do_not_invoke_provider():
    retriever, provider = Retriever([]), Provider([])
    engine = RerankingRetriever(retriever, provider)
    assert engine.search(' ') == []
    assert retriever.calls == []
    assert engine.search('q') == []
    assert provider.calls == []


@pytest.mark.parametrize('candidates', [[hit('A'),hit('A')], [object()], [hit('A'),hit('B'),hit('C')]])
def test_bad_candidates_rejected_before_inference(candidates):
    provider = Provider([])
    engine = RerankingRetriever(Retriever([]), provider, candidate_k=2)
    with pytest.raises((TypeError, ValueError)):
        engine.rerank('q', candidates, top_k=1)
    assert not provider.calls


def test_model_change_rejected():
    provider = Provider([1])
    engine = RerankingRetriever(Retriever([hit('A')]), provider)
    provider.model_id = 'fake:v2'
    with pytest.raises(ValueError, match='model changed'):
        engine.search('q')
    assert not provider.calls


def test_provider_failure_propagates():
    class Failing(Provider):
        def score(self, query, documents):
            raise RuntimeError('unavailable')
    with pytest.raises(RuntimeError, match='unavailable'):
        RerankingRetriever(Retriever([hit('A')]), Failing([])).search('q')
