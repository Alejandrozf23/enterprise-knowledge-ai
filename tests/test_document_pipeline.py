from copy import deepcopy
import pytest
from eka.application.document_pipeline import DocumentPipeline
from eka.embeddings.embedding_repository import ModelSpec
from eka.application.pipeline_models import validate_artifact
from scripts.evaluate_document_pipeline import fixture_artifact, FakeProvider


class Audit:
    def __init__(self): self.events=[]
    def start(self,*args): self.events.append('start')
    def link_documents(self,*args): self.events.append('link')
    def finish(self,run_id,**kwargs): self.events.append(kwargs)


class Docs:
    def __init__(self,events,fail=False): self.events=events; self.fail=fail
    def save_artifact(self,a):
        self.events.append('documents')
        if self.fail: raise RuntimeError('docs')


class Vectors:
    def __init__(self,events,fail=False): self.events=events; self.fail=fail
    def save(self,m,r):
        self.events.append('vectors')
        if self.fail: raise RuntimeError('vectors')


class Provider(FakeProvider):
    def __init__(self,events,fail=False): self.events=events; self.fail=fail
    def embed(self,texts):
        self.events.append('inference')
        if self.fail: raise RuntimeError('inference')
        return super().embed(texts)


def setup(fail=None):
    e=[]; a=Audit(); p=Provider(e,fail=='embeddings')
    m=ModelSpec(p.model_id,'synthetic',3,True)
    return DocumentPipeline(Docs(e,fail=='documents'),Vectors(e,fail=='vector_persistence'),p,m,audit=a),e,a


def test_success_and_replay():
    p,e,a=setup(); art=fixture_artifact('test')
    r=p.process(art); r2=p.process(art)
    assert e==['documents','inference','vectors']*2
    assert r.artifact_id==r2.artifact_id and r.run_id!=r2.run_id
    assert r.document_count==r.chunk_count==r.embedding_count==3
    assert a.events[-1]['status']=='COMPLETED'


@pytest.mark.parametrize('stage,expected',[('documents',['documents']),('embeddings',['documents','inference']),('vector_persistence',['documents','inference','vectors'])])
def test_failure(stage,expected):
    p,e,a=setup(stage)
    with pytest.raises(RuntimeError): p.process(fixture_artifact('test'))
    assert e==expected
    assert a.events[-1]['status']=='FAILED' and a.events[-1]['failed_stage']==stage


@pytest.mark.parametrize('batch',[True,False,0,-1,1.5,'2'])
def test_invalid_batch(batch):
    p,e,a=setup()
    with pytest.raises((TypeError,ValueError)): p.process(fixture_artifact('test'),batch_size=batch)
    assert not e and not a.events


@pytest.mark.parametrize('change',['stats','source','chunk','duplicate','schema'])
def test_invalid_artifact(change):
    p,e,a=setup(); art=fixture_artifact('test')
    if change=='stats': art['stats']['unique']=5
    if change=='source': art['source']['key']='bad'
    if change=='chunk': art['documents'][0]['chunks'][0]['chunk_id']='bad'
    if change=='duplicate': art['documents'][1]=deepcopy(art['documents'][0])
    if change=='schema': art['schema_version']=2
    with pytest.raises(ValueError): p.process(art)
    assert not e and not a.events


def test_identity_matches_s3():
    from eka.infrastructure.aws.document_persistence import build_immutable_artifact
    art=fixture_artifact('test')
    key,_=build_immutable_artifact(art['source']['bucket'],art['source']['key'],art)
    assert key=='processed/v2/'+validate_artifact(art)[0]+'.json'


@pytest.mark.parametrize('field,value',[('model_id','other'),('dimensions',4)])
def test_model_mismatch(field,value):
    p,e,a=setup(); setattr(p.provider,field,value)
    with pytest.raises(ValueError): p.process(fixture_artifact('test'))
    assert not e and not a.events


def test_audit_failure_preserves_original():
    p,e,a=setup('documents')
    def fail(*args,**kwargs): raise OSError('audit unavailable')
    a.finish=fail
    with pytest.raises(RuntimeError,match='docs'): p.process(fixture_artifact('test'))


def test_final_audit_failure_propagates():
    p,e,a=setup()
    def fail(*args,**kwargs): raise OSError('audit unavailable')
    a.finish=fail
    with pytest.raises(OSError): p.process(fixture_artifact('test'))
    assert e==['documents','inference','vectors']
