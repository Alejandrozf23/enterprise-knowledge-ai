import pytest
from eka.context.context_models import Evidence
from eka.evaluation.generative_models import Claim, NLIPair, NLIPrediction, Relation
from eka.evaluation.generative_evaluator import GenerativeEvaluator
from eka.evaluation.generative_metrics import claim_metrics, abstention_metrics, binary_metrics
from eka.evaluation.generative_gates import generative_gate
from eka.infrastructure.ml.local_nli_provider import LocalNLIProvider
from scripts.evaluate_generative import FixtureProvider, evaluate, load

E = NLIPrediction(1,0,0)
N = NLIPrediction(0,1,0)
C = NLIPrediction(0,0,1)

@pytest.mark.parametrize('values',[(True,0,0),(float('nan'),0,0),(.5,.5,.5),(-1,1,1),(float('inf'),0,0)])
def test_invalid_probabilities(values):
    with pytest.raises(ValueError): NLIPrediction(*values)

@pytest.mark.parametrize('prediction,relation',[(E,Relation.ENTAILMENT),(N,Relation.NEUTRAL),(C,Relation.CONTRADICTION)])
def test_relation(prediction,relation): assert prediction.relation==relation

class Provider:
    def __init__(self,*rows): self.rows=rows; self.calls=0
    def predict(self,pairs): self.calls+=1; self.pairs=pairs; return self.rows

def test_citation_distinctions_and_conflicts():
    p=Provider(E,N,E,C)
    claims=(Claim('a',('S2','S9')),Claim('b',('S1',)))
    evidence=(Evidence('S1','one',()),Evidence('S2','two',()))
    rows=GenerativeEvaluator(p).evaluate(claims,evidence)
    assert p.pairs==(NLIPair('one','a'),NLIPair('two','a'),NLIPair('one','b'),NLIPair('two','b'))
    assert rows[1].relation==Relation.CONTRADICTION
    assert claim_metrics(rows)==dict(claim_count=2,citation_count=3,faithfulness=.5,contradiction_rate=.5,neutral_rate=0,citation_validity=2/3,citation_correctness=1/3,citation_completeness=.5)

def test_no_evidence():
    p=Provider(); result=GenerativeEvaluator(p).summarize([Claim('x')],[])
    assert result['neutral_rate']==1 and result['citation_validity'] is None and p.calls==0

def test_empty_metrics(): assert claim_metrics([])['faithfulness'] is None

def test_duplicate_evidence():
    with pytest.raises(ValueError): GenerativeEvaluator(Provider()).evaluate([], [Evidence('S1','x',())]*2)

def test_pair_budget():
    with pytest.raises(ValueError): GenerativeEvaluator(Provider(),max_pairs=1).evaluate([Claim('x')]*2,[Evidence('S1','x',())])

def test_bad_provider_output():
    with pytest.raises(ValueError): GenerativeEvaluator(Provider()).evaluate([Claim('x')],[Evidence('S1','x',())])

def test_abstention():
    assert abstention_metrics([(True,True,True),(True,False,False),(False,True,False),(False,False,False)])==dict(query_count=4,coverage=.5,correct_abstention_rate=.5,false_abstention_rate=.5,selective_risk=.5)

def test_binary(): assert binary_metrics(108,20,12,60)['f1']==pytest.approx(216/248)

@pytest.mark.parametrize('value',[None,float('nan'),True,-1,1.1,.89])
def test_gate_fails_closed(value): assert not generative_gate({'f1':value},minimums={'f1':.9})['passed']

def test_gate_pass(): assert generative_gate({'f1':.9,'fpr':.1},minimums={'f1':.9},maximums={'fpr':.1})['passed']

def test_lazy_provider():
    p=LocalNLIProvider(revision='a'*40)
    assert p.predict(())==() and p._runtime is None
    with pytest.raises(TypeError): p.predict([])

@pytest.mark.parametrize('kwargs',[{'revision':'main'},{'revision':'a'*40,'batch_size':True},{'revision':'a'*40,'max_length':513}])
def test_invalid_provider_config(kwargs):
    with pytest.raises(ValueError): LocalNLIProvider(**kwargs)

def test_fixture_runner():
    cases,_=load('nli_cases.json'); answers,_=load('annotated_answers.json')
    labels={NLIPair(c['premise'],c['hypothesis']):c['expected'] for c in cases}
    for a in answers:
        for c in a['claims']:
            for e in a['evidence']: labels[NLIPair(e['text'],c['text'])]=c['relations'][e['id']]
    report=evaluate(FixtureProvider(labels),cases,answers)
    assert report['nli']['metrics']['f1']==1
    assert report['annotated_answers']['metrics']['faithfulness']==4/6
    assert report['annotated_answers']['metrics']['citation_validity']==4/5
    assert report['annotated_answers']['metrics']['citation_correctness']==1/5
    assert report['annotated_answers']['abstention']['selective_risk']==2/6


def test_actual_rag_prompt_evidence():
    import json
    from dataclasses import replace
    from eka.application.rag_factory import build_rag_service
    from eka.context.token_counter import WordCounter
    from eka.evaluation.generative_evaluator import evidence_from_request
    from eka.generation.generation_models import GenerationResult, TokenUsage
    from eka.retrieval.retrieval_models import ChunkMetadata
    from eka.retrieval.retrieval_adapters import LexicalRetrieverAdapter

    class CapturingProvider:
        def generate(self,request,config):
            self.request=request
            return GenerationResult('fake',request.request_digest,json.dumps(dict(status='ANSWERED',answer='S3 stores objects.',citations=['S1'])), 'end_turn',TokenUsage(100,20,120),1,None,100)

    provider=CapturingProvider()
    catalog={'a':ChunkMetadata('a','doc','S3 stores objects.'),'b':ChunkMetadata('b','doc','S3 uses buckets.')}
    result=build_rag_service({'bm25':LexicalRetrieverAdapter.from_bm25(catalog)},provider,WordCounter(),counter_id='word').answer('S3')
    evidence=evidence_from_request(provider.request,result)
    assert len(evidence)==2 and result.citations==('S1',)
    assert GenerativeEvaluator(Provider(E,N)).summarize([Claim(result.answer,result.citations)],evidence)['faithfulness']==1
    with pytest.raises(ValueError): evidence_from_request(provider.request,replace(result,request_digest='wrong'))


def test_adapter_fp32_and_label_order():
    torch=pytest.importorskip('torch')
    from types import SimpleNamespace
    class Model:
        config=SimpleNamespace(max_position_embeddings=512)
        def __call__(self,**inputs):
            return SimpleNamespace(logits=torch.tensor([[1.,2.,3.]]*len(inputs['input_ids']),dtype=torch.float16))
    calls=[]
    def tokenizer(premises,hypotheses,**kwargs):
        calls.append(kwargs)
        return {'input_ids':torch.zeros((len(premises),5),dtype=torch.long)}
    p=LocalNLIProvider(revision='a'*40,batch_size=2)
    p._runtime=(torch,tokenizer,Model(),{'entailment':2,'neutral':0,'contradiction':1})
    predictions=p.predict((NLIPair('a','b'),)*3)
    assert len(predictions)==3 and all(v.relation==Relation.ENTAILMENT for v in predictions)
    assert len(calls)==2 and all(c['truncation'] is False for c in calls)
    p._max_length=4
    with pytest.raises(ValueError,match='token limit'): p.predict((NLIPair('a','b'),))
