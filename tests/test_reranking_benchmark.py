from eka.retrieval.retrieval_models import FusedHit
from scripts.evaluate_reranking import evaluate


class Hybrid:
    def __init__(self): self.calls = []
    def search(self, query, *, top_k):
        self.calls.append((query, top_k))
        return [FusedHit(c, 'doc-'+c, c, .03, ()) for c in ['A','B','C']][:top_k]


class Provider:
    model_id = 'fake:v1'
    def score(self, query, documents):
        return [10. if d == 'C' else -1. for d in documents]


def test_paired_ablation_uses_identical_candidates():
    hybrids = {10: Hybrid(), 20: Hybrid()}
    queries = [dict(query_id='Q1', query='query', category='test', relevance={'C':3})]
    report = evaluate(hybrids, Provider(), {c:c for c in 'ABC'}, queries)
    assert len(report) == 6
    assert hybrids[10].calls == [('query',10)]
    assert hybrids[20].calls == [('query',20)]
    for depth in (5,10,20):
        base, reranked = (report[f'{name}_{depth}'] for name in ('rrf','cross_encoder'))
        a,b = base['results'][0],reranked['results'][0]
        assert a['candidate_labels'] == b['candidate_labels'] == ['A','B','C']
        assert a['candidate_recall'] == b['candidate_recall'] == 1.
        assert a['mrr'] == 1/3 and b['mrr'] == 1.
        assert a['pairs_scored'] == 0 and b['pairs_scored'] == 3
        assert b['retrieved'][0]['original_rank'] == 3
        assert b['retrieval_ms'] == a['retrieval_ms']
        assert b['latency_ms'] >= a['latency_ms']
