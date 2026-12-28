import math
from pathlib import Path
import pytest
from eka.evaluation.advanced_metrics import average_precision_at_k, ranking_metrics, answerability_metrics
from eka.evaluation.bootstrap import paired_bootstrap
from eka.evaluation.paired_evaluation import compare
from eka.evaluation.evaluation_dataset import load_dataset, validate_dataset
from eka.evaluation.pareto import pareto_frontier
from eka.evaluation.regression_gates import quality_gate
from scripts.evaluate_advanced_retrieval import evaluate, compare_experiments


def test_ap():
    assert average_precision_at_k(list('ABCDE'),{'A','C','E'},5)==pytest.approx((1+2/3+3/5)/3)
    assert average_precision_at_k(['A'],{'A','B'},5)==.5

@pytest.mark.parametrize('k',[0,-1,True,1.5])
def test_invalid_k(k):
    with pytest.raises((ValueError,TypeError)): average_precision_at_k(['A'],{'A'},k)


def test_no_relevance():
    with pytest.raises(ValueError): average_precision_at_k([],set(),5)
    with pytest.raises(ValueError): ranking_metrics(['A'],{'A':1})


def test_duplicates():
    with pytest.raises(ValueError): average_precision_at_k(['A','A'],{'A'},5)


def test_graded():
    qrels={'A':3,'B':2,'C':2,'D':1,'E':0,'F':0}
    a=ranking_metrics(list('AEFBC'),qrels,5,1)
    b=ranking_metrics(list('BCADE'),qrels,5,1)
    assert a['ap']==pytest.approx(.525) and b['ap']==1
    assert a['ndcg']>b['ndcg']
    assert ranking_metrics(list('ABCDE'),qrels,5)['ndcg']==1


def test_paired():
    a=dict(a=.6,b=1,c=.8,d=.5,e=.9); b=dict(a=.9,b=.5,c=1,d=.8,e=.9)
    r=compare(a,b,samples=1000)
    assert (r['wins'],r['ties'],r['losses'])==(3,1,1)
    assert r['mean_delta']==pytest.approx(.06)
    assert r['ci_lower']<0<r['ci_upper']
    assert r==compare(a,b,samples=1000)


def test_family_bootstrap():
    a=dict(a=.1,b=.1,c=.2); b=dict(a=.2,b=.2,c=.4)
    r=paired_bootstrap(a,b,families=dict(a='x',b='x',c='y'),samples=100)
    assert r['unit_count']==2 and r['unit']=='family'
    assert r['mean_delta']==pytest.approx(.4/3)

@pytest.mark.parametrize('bad',[True,float('nan'),float('inf'),-1,2])
def test_invalid_score(bad):
    with pytest.raises((ValueError,TypeError)): paired_bootstrap({'a':0},{'a':bad})


def test_pair_mismatch():
    with pytest.raises(ValueError): compare({'a':0},{'b':0})


def test_answerability():
    r=answerability_metrics(dict(a=True,b=False,c=False),dict(a=True,b=True,c=False))
    assert r['false_acceptance_rate']==.5 and r['accuracy']==pytest.approx(2/3)
    assert answerability_metrics({'a':True},{'a':False})['false_acceptance_rate'] is None


def test_gates():
    assert quality_gate({'recall':1},{'recall':.99},{'recall':.01})['passed']
    assert not quality_gate({'recall':1},{'recall':.8},{'recall':0})['passed']


def test_pareto():
    rows=[dict(id='A',quality=.8,latency_ms=20),dict(id='B',quality=.9,latency_ms=50),dict(id='C',quality=.9,latency_ms=80),dict(id='D',quality=.9,latency_ms=50)]
    assert [r['id'] for r in pareto_frontier(rows)]==['A','B','D']
    assert pareto_frontier([])==[]

@pytest.mark.parametrize('field,bad',[('quality',True),('quality',float('nan')),('quality',2),('latency_ms',-1),('latency_ms',float('inf'))])
def test_pareto_invalid(field,bad):
    row=dict(id='A',quality=.8,latency_ms=20); row[field]=bad
    with pytest.raises((ValueError,TypeError)): pareto_frontier([row])


def test_dataset_and_offline_evaluation():
    corpus,queries,qrels,digests=load_dataset(Path(__file__).resolve().parents[1]/'datasets/retrieval_v2')
    assert len(corpus)==32 and len(queries)==30 and len(digests)==3
    rows=[q for q in queries if q['split']=='validation']
    report=evaluate(corpus,rows,qrels)
    assert report['bm25']['overall']['answerable_count']==6
    assert sum(r['metrics'] is None for r in report['bm25']['results'])==2
    assert compare_experiments(report)=={}
    modified=[dict(q) for q in queries]; modified[0]['split']='test'
    with pytest.raises(ValueError,match='leakage'): validate_dataset(corpus,modified,qrels)


def test_live_contract_fake():
    corpus={'A':'storage','B':'compute'}
    queries=[dict(query_id='Q',query='storage',family_id='F',category='identifier',answerable=True)]
    qrels={'Q':{'A':3,'B':0}}
    report=evaluate(corpus,queries,qrels,live=lambda q:{'hybrid_rrf':(['B','A'],1,None),'cross_encoder':(['A','B'],2,4.5)},threshold=4)
    assert report['cross_encoder']['overall']['mrr']==1
    assert report['cross_encoder']['answerability']['accuracy']==1
    assert compare_experiments(report)['hybrid_rrf_vs_cross_encoder']['mrr']['wins']==1
