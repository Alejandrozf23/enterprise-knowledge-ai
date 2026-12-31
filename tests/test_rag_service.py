import json
from decimal import Decimal
from types import SimpleNamespace
import pytest

from eka.application.rag_factory import build_rag_service
from eka.application.rag_models import RAGConfig, RAGExecutionError
from eka.application.rag_service import RAGService
from eka.application.rag_telemetry import StageTimer
from eka.context.context_assembler import ContextAssembler
from eka.context.token_counter import WordCounter
from eka.generation.generation_cost import TokenPricing
from eka.generation.generation_errors import GenerationError
from eka.generation.generation_models import GenerationResult, TokenUsage
from eka.prompting.prompt_builder import PromptBuilder
from eka.retrieval.retrieval_models import ChunkMetadata
from eka.retrieval.retrieval_adapters import LexicalRetrieverAdapter


class Provider:
    def __init__(self, response=None, error=None):
        self.response = response or dict(status='ANSWERED', answer='S3 stores objects.', citations=['S1'])
        self.error = error
        self.calls = 0
    def generate(self, request, config):
        self.calls += 1
        if self.error: raise self.error
        return GenerationResult('fake', request.request_digest, json.dumps(self.response), 'end_turn', TokenUsage(100, 20, 120), 1, None, 100)


class Retriever:
    def __init__(self, hits, error=None): self.hits, self.error, self.calls = hits, error, 0
    def search(self, question, *, top_k):
        self.calls += 1
        if self.error: raise self.error
        return self.hits[:top_k]


def service(retriever, provider, **kwargs):
    counter = WordCounter()
    return RAGService(retriever, ContextAssembler(counter), PromptBuilder(counter, counter_id='word'), provider,
                      pricing=TokenPricing(Decimal('.035'), Decimal('.14')), **kwargs)


def hit(cid='c1', content='S3 stores objects.'):
    return SimpleNamespace(chunk_id=cid, document_id='doc', content=content)


@pytest.mark.parametrize('kwargs', [{'candidate_k':True}, {'candidate_k':0}, {'final_top_k':11}, {'evidence_budget':-1}, {'context_window':10}])
def test_invalid_config(kwargs):
    with pytest.raises((ValueError, TypeError)): RAGConfig(**kwargs)


@pytest.mark.parametrize('question', ['', '  ', None, 1])
def test_invalid_question(question):
    r, p = Retriever([hit()]), Provider()
    with pytest.raises((ValueError, TypeError)): service(r,p).answer(question)
    assert r.calls == p.calls == 0


def test_success():
    r,p = Retriever([hit(),hit('c2')]),Provider()
    result=service(r,p).answer('S3?')
    assert result.status == 'ANSWERED' and result.citations == ('S1',)
    assert [s.chunk_id for s in result.sources[0][1]] == ['c1','c2']
    assert result.telemetry.usage.total_tokens == 120
    assert result.telemetry.estimated_cost_usd == Decimal('.0000063')
    assert r.calls == p.calls == 1
    assert result.request_digest and result.template_digest
    assert dict(result.telemetry.stages_ms).keys() == {'retrieval','context_assembly','prompt_construction','generation','citation_resolution'}


@pytest.mark.parametrize('hits,budget,reason', [([],96,'no_candidates'),([hit()],0,'no_selected_evidence')])
def test_short_circuit(hits,budget,reason):
    p=Provider(); result=service(Retriever(hits),p,config=RAGConfig(evidence_budget=budget)).answer('S3?')
    assert result.abstention_reason == reason and result.status == 'INSUFFICIENT_EVIDENCE'
    assert p.calls == result.telemetry.generation_calls == 0


def test_model_abstention():
    p=Provider(dict(status='INSUFFICIENT_EVIDENCE',answer=None,citations=[]))
    result=service(Retriever([hit()]),p).answer('Unknown?')
    assert result.abstention_reason == 'model_abstention' and result.telemetry.usage.total_tokens==120


def test_invalid_citation_keeps_cost():
    p=Provider(dict(status='ANSWERED',answer='wrong',citations=['S8']))
    with pytest.raises(RAGExecutionError) as error: service(Retriever([hit()]),p).answer('S3?')
    assert error.value.code=='answer_contract_violation' and error.value.telemetry.usage.total_tokens==120
    assert error.value.telemetry.estimated_cost_usd==Decimal('.0000063')


def test_infrastructure_error():
    p=Provider()
    with pytest.raises(RAGExecutionError) as error: service(Retriever([],RuntimeError('private')),p).answer('S3?')
    assert error.value.stage=='retrieval' and p.calls==0 and 'private' not in str(error.value)


def test_uncertain_cost():
    p=Provider(error=GenerationError('provider_call_failed',potential_input_tokens=100,potential_output_tokens=20))
    with pytest.raises(RAGExecutionError) as error: service(Retriever([hit()]),p).answer('S3?')
    assert error.value.telemetry.potential_cost_usd==Decimal('.0000063')
    assert error.value.telemetry.usage is None


def test_reranking_and_scope():
    catalog={c:ChunkMetadata(c,'doc',text) for c,text in [('a','S3 objects'),('b','S3 buckets')]}
    class Scorer:
        model_id='fake'
        def score(self, query, documents): return [1 if 'buckets' in text else 0 for text in documents]
    p=Provider(); result=build_rag_service({'bm25':LexicalRetrieverAdapter.from_bm25(catalog)},p,WordCounter(),counter_id='word',reranker_provider=Scorer()).answer('S3')
    assert result.sources[0][1][0].chunk_id=='b' and 'reranking' in dict(result.telemetry.stages_ms)


def test_reranker_cannot_add_chunk():
    class Bad:
        def rerank(self,*args,**kwargs): return [hit('excluded')]
    p=Provider()
    with pytest.raises(RAGExecutionError) as error: service(Retriever([hit()]),p,reranker=Bad()).answer('S3?')
    assert error.value.stage=='reranking' and p.calls==0


def test_timer():
    timer=StageTimer(iter([0,.25,.5,.75]).__next__)
    assert timer.run('a',lambda x:x,3)==3
    with pytest.raises(ZeroDivisionError): timer.run('a',lambda:1/0)
    assert timer.timings=={'a':500}
    timer.timings['a']=0
    assert timer.timings=={'a':500}
