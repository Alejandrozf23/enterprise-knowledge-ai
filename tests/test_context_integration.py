import json
from pathlib import Path
import pytest
from scripts.evaluate_context_assembly import evaluate
from eka.evaluation.evaluation_dataset import load_dataset

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    path = ROOT / 'datasets/retrieval_v2'
    corpus, queries, qrels, digests = load_dataset(path)
    report = dict(digests=digests, split='dev', relevance_threshold=2,
                  experiments={'oracle_fixture': {'results': [
                      dict(query_id=q['query_id'], ranking=list(qrels[q['query_id']]))
                      for q in queries if q['split']=='dev']}})
    return path, report


def test_replay():
    path, report = fixture()
    result = evaluate(path, report, [0,1000])['experiments']
    assert result['oracle_fixture:0']['summary']['context_recall'] == 0
    assert result['oracle_fixture:1000']['summary']['context_recall'] == 1
    assert result['oracle_fixture:1000']['summary']['reference_integrity_count'] == 12
    assert result['oracle_fixture:1000']['summary']['budget_overflow_count'] == 0


def test_dataset_mismatch():
    path, report = fixture()
    report['digests'] = {}
    with pytest.raises(ValueError, match='mismatch'):
        evaluate(path, report, [24])


def test_test_split_protected():
    path, report = fixture()
    report['split'] = 'test'
    with pytest.raises(ValueError, match='dev/validation'):
        evaluate(path, report, [24])
