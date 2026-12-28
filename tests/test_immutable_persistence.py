import json
import sys
from io import BytesIO
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError
from eka.documents.document_batch_validator import validate_document_batch
from eka.infrastructure.aws.document_persistence import build_immutable_artifact, persist_immutable_batch
from eka.infrastructure.aws.s3_ingestion import process_s3_event
from eka.infrastructure.aws.lambda_handler import lambda_handler


def error(status, code):
    return ClientError({'Error': {'Code': code}, 'ResponseMetadata': {'HTTPStatusCode': status}}, 'PutObject')


class FakeS3:
    def __init__(self, failures=()):
        self.failures = list(failures)
        self.objects = {}
        self.calls = []

    def put_object(self, **kwargs):
        self.calls.append(kwargs)
        assert kwargs['IfNoneMatch'] == '*'
        if self.failures:
            failure = self.failures.pop(0)
            if failure is not None:
                raise failure
        key = (kwargs['Bucket'], kwargs['Key'])
        if key in self.objects:
            raise error(412, 'PreconditionFailed')
        self.objects[key] = kwargs['Body']

    def get_object(self, **kwargs):
        return {'Body': BytesIO(b'[{"title":"RAG","content":"one"}]')}


def report(content='one', duplicate=False):
    doc = {'title': 'RAG', 'content': content}
    return validate_document_batch([doc, doc] if duplicate else [doc])


def event(*keys):
    return {'Records': [{'s3': {'bucket': {'name': 'b'}, 'object': {'key': k}}} for k in keys]}


def test_artifact_deterministic_and_body_hash():
    import hashlib
    key, body = build_immutable_artifact('b', 'incoming/a.json', report())
    assert (key, body) == build_immutable_artifact('b', 'incoming/a.json', report())
    assert key == f'processed/v2/{hashlib.sha256(body).hexdigest()}.json'
    assert json.loads(body)['schema_version'] == 1


@pytest.mark.parametrize('bucket,key,batch', [('other','incoming/a.json',report()), ('b','incoming/b.json',report()), ('b','incoming/a.json',report('two')), ('b','incoming/a.json',report(duplicate=True))])
def test_distinct_artifacts(bucket,key,batch):
    assert build_immutable_artifact(bucket,key,batch)[0] != build_immutable_artifact('b','incoming/a.json',report())[0]


def test_repeated_write_and_changed_content():
    client = FakeS3()
    first = persist_immutable_batch(client,'b','incoming/a.json',report())
    second = persist_immutable_batch(client,'b','incoming/a.json',report())
    third = persist_immutable_batch(client,'b','incoming/a.json',report('two'))
    assert first == (second[0], 'written')
    assert second[1] == 'already_exists'
    assert third[0] != first[0] and len(client.objects) == 2


def test_conflict_retry():
    client = FakeS3([error(409,'ConditionalRequestConflict')]*2)
    waits=[]
    assert persist_immutable_batch(client,'b','incoming/a.json',report(),sleep=waits.append,jitter=lambda a,b:b)[1] == 'written'
    assert waits == [0.1,0.2] and len(client.calls)==3


def test_conflict_exhausted():
    client=FakeS3([error(409,'ConditionalRequestConflict')]*3)
    with pytest.raises(ClientError):
        persist_immutable_batch(client,'b','incoming/a.json',report(),sleep=lambda _:None)
    assert len(client.calls)==3


@pytest.mark.parametrize('status,code', [(403,'AccessDenied'),(503,'SlowDown'),(412,'Unexpected'),(409,'OtherConflict')])
def test_unhandled_errors_propagate(status,code):
    client=FakeS3([error(status,code)])
    with pytest.raises(ClientError):
        persist_immutable_batch(client,'b','incoming/a.json',report())
    assert len(client.calls)==1


def test_partial_failure_and_replay():
    client=FakeS3([None,error(403,'AccessDenied')])
    e=event('incoming/a.json','incoming/b.json')
    with pytest.raises(ClientError):
        process_s3_event(e,client,persist_results=True,immutable_results=True)
    result=process_s3_event(e,client,persist_results=True,immutable_results=True)
    assert [r['persistence_status'] for r in result['results']]==['already_exists','written']
    assert len(client.objects)==2


def test_handler_summary(monkeypatch,caplog):
    client=FakeS3()
    monkeypatch.setenv('PERSIST_RESULTS','true')
    monkeypatch.setenv('IMMUTABLE_RESULTS','true')
    monkeypatch.setitem(sys.modules,'boto3',SimpleNamespace(client=lambda service:client))
    lambda_handler(event('incoming/a.json'),None)
    lambda_handler(event('incoming/a.json'),None)
    assert 'persistence_summary {"already_exists": 0, "written": 1}' in caplog.messages
    assert 'persistence_summary {"already_exists": 1, "written": 0}' in caplog.messages


def test_invalid_flag():
    with pytest.raises(ValueError):
        process_s3_event(event(),FakeS3(),immutable_results=True)
    with pytest.raises(TypeError):
        process_s3_event(event(),FakeS3(),immutable_results=1)


def test_sdk_supports_conditional_put():
    from botocore.session import get_session
    model=get_session().get_service_model('s3').operation_model('PutObject')
    assert 'IfNoneMatch' in model.input_shape.members
