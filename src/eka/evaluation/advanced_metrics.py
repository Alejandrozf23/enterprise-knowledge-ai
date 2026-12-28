"""Ranking metrics with explicit relevance and denominator conventions."""
from math import fsum
from .retrieval_metrics import (_top_k, precision_at_k, recall_at_k,
    reciprocal_rank_at_k, ndcg_at_k, hit_at_k, dcg)


def average_precision_at_k(ranking, relevant, k):
    results = _top_k(ranking, k)
    if not relevant:
        raise ValueError('AP requires relevant documents')
    hits = 0
    contributions = []
    for rank, identifier in enumerate(results, 1):
        if identifier in relevant:
            hits += 1
            contributions.append(hits / rank)
    return fsum(contributions) / len(relevant)


def ranking_metrics(ranking, qrels, k=5, threshold=2):
    if type(threshold) is not int or not 1 <= threshold <= 3:
        raise ValueError('invalid relevance threshold')
    dcg(list(qrels.values()))  # reuse grade validation
    relevant = {d for d, g in qrels.items() if g >= threshold}
    if not relevant:
        raise ValueError('ranking evaluation requires binary relevant evidence')
    return dict(precision=precision_at_k(ranking, relevant, k),
                recall=recall_at_k(ranking, relevant, k),
                mrr=reciprocal_rank_at_k(ranking, relevant, k),
                hit_rate=hit_at_k(ranking, relevant, k),
                ap=average_precision_at_k(ranking, relevant, k),
                ndcg=ndcg_at_k(ranking, qrels, k))


def answerability_metrics(expected, accepted):
    if expected.keys() != accepted.keys() or not expected:
        raise ValueError('query identities must match and be nonempty')
    if any(type(v) is not bool for m in (expected, accepted) for v in m.values()):
        raise TypeError('decisions must be booleans')
    positive = sum(expected.values())
    negative = len(expected) - positive
    tp = sum(expected[q] and accepted[q] for q in expected)
    fp = sum(not expected[q] and accepted[q] for q in expected)
    return dict(tp=tp, fp=fp, fn=positive-tp, tn=negative-fp,
                acceptance_rate=tp/positive if positive else None,
                false_acceptance_rate=fp/negative if negative else None,
                abstention_rate=(negative-fp)/negative if negative else None,
                accuracy=(tp+negative-fp)/len(expected))
