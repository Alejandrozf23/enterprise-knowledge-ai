import json
import sys
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace

import pytest
from eka.documents.document_batch_validator import validate_document_batch
from eka.infrastructure.aws.document_persistence import build_persisted_batch, persist_s3_batch
from eka.infrastructure.aws.lambda_handler import lambda_handler
from eka.infrastructure.aws.s3_ingestion import process_s3_event


class FakeS3:
    def __init__(self, fail=False):
        self.writes = []
        self.fail = fail

    def get_object(self, *, Bucket, Key):
        return {'Body': BytesIO(b'[{"title":"RAG","content":"one two"},'
                                b'{"title":" rag ","content":"one two"}]')}

    def put_object(self, **kwargs):
        if self.fail:
            raise RuntimeError('write failed')
        self.writes.append(kwargs)


def event():
    return {'Records': [{'s3': {'bucket': {'name': 'test-input'},
                                'object': {'key': 'incoming/a.json'}}}]}


def report(content='caf\u00e9 uno'):
    return validate_document_batch([{'title': ' RAG ', 'content': content}])


def test_payload_contract_and_no_mutation():
    source = report()
    original = deepcopy(source)
    payload = build_persisted_batch('test-input', 'incoming/a.json', source)
    assert source == original
    assert payload['schema_version'] == 1
    assert payload['source'] == {'bucket': 'test-input', 'key': 'incoming/a.json'}
    assert payload['stats'] == {'total': 1, 'unique': 1, 'duplicates': 0}
    document = payload['documents'][0]
    assert document['title'] == 'rag'
    assert document['chunks'][0]['content'] == 'caf\u00e9 uno'
    assert len(document['document_id']) == len(document['chunks'][0]['chunk_id']) == 64


def test_overlap_and_empty_content():
    payload = build_persisted_batch('b', 'incoming/a.json', report(' '.join(map(str, range(101)))))
    chunks = payload['documents'][0]['chunks']
    assert [c['word_count'] for c in chunks] == [100, 21]
    assert chunks[0]['content'].split()[-20:] == chunks[1]['content'].split()[:20]
    assert build_persisted_batch('b','incoming/a.json',report(''))['documents'][0]['chunks'] == []


def test_s3_write_contract_and_determinism():
    client = FakeS3()
    source = report()
    key = persist_s3_batch(client, 'b', 'incoming/a.json', source)
    assert persist_s3_batch(client, 'b', 'incoming/a.json', source) == key
    first, second = client.writes
    assert first == second
    assert first['Bucket'] == 'b' and first['Key'] == key
    assert first['ContentType'] == 'application/json'
    assert first['ServerSideEncryption'] == 'AES256'
    assert json.loads(first['Body'])['documents'][0]['content'] == 'caf\u00e9 uno'


def test_pipeline_default_and_enabled():
    client = FakeS3()
    result = process_s3_event(event(), client)
    assert client.writes == [] and 'output_key' not in result['results'][0]
    result = process_s3_event(event(), client, persist_results=True)
    assert result['results'][0]['output_key'] == client.writes[0]['Key']
    assert json.loads(client.writes[0]['Body'])['stats'] == {'total': 2,'unique': 1,'duplicates': 1}


def test_handler_enabled(monkeypatch, caplog):
    client = FakeS3()
    monkeypatch.setenv('PERSIST_RESULTS', 'true')
    monkeypatch.setitem(sys.modules, 'boto3', SimpleNamespace(client=lambda service: client))
    result = lambda_handler(event(), None)
    assert result['results'][0]['output_key'] == client.writes[0]['Key']
    assert any('ingestion_summary' in message for message in caplog.messages)


def test_write_failure_propagates_without_success(monkeypatch, caplog):
    monkeypatch.setenv('PERSIST_RESULTS', 'true')
    monkeypatch.setitem(sys.modules, 'boto3', SimpleNamespace(client=lambda service: FakeS3(fail=True)))
    with pytest.raises(RuntimeError, match='write failed'):
        lambda_handler(event(), None)
    assert not any('ingestion_summary' in m or 'Successfully processed' in m for m in caplog.messages)
