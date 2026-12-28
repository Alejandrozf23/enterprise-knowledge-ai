import pytest
from eka.documents.document_identity import build_document_id, build_chunk_id, build_output_key
from eka.documents.document_models import NormalizedDocument
from eka.documents.document_normalizer import normalize_document


def doc(title, content):
    return NormalizedDocument(**normalize_document(title, content))


def test_normalized_identity():
    value = build_document_id(doc(' RAG ', ' uno '))
    assert value == build_document_id(doc('rag', 'uno'))
    assert len(value) == 64
    assert int(value, 16) >= 0


@pytest.mark.parametrize('title,content', [('other','uno'), ('rag','dos')])
def test_identity_changes(title, content):
    assert build_document_id(doc('rag','uno')) != build_document_id(doc(title, content))


def test_chunk_identity():
    assert build_chunk_id('a', 0, 'x') == build_chunk_id('a', 0, 'x')
    assert len({build_chunk_id('a', 0, 'x'), build_chunk_id('a', 1, 'x'),
                build_chunk_id('b', 0, 'x'), build_chunk_id('a', 0, 'y')}) == 4


def test_output_key():
    key = build_output_key('bucket', 'incoming/a.json')
    assert key.startswith('processed/') and key.endswith('.json')
    assert key == build_output_key('bucket', 'incoming/a.json')
    assert key != build_output_key('bucket', 'incoming/a.jsonl')
    assert key != build_output_key('other', 'incoming/a.json')
    with pytest.raises(ValueError):
        build_output_key('bucket', 'processed/a.json')


def test_invalid_identity_inputs():
    with pytest.raises(TypeError):
        build_document_id({})
    with pytest.raises(TypeError):
        build_chunk_id('a', True, 'x')
    with pytest.raises(ValueError):
        build_chunk_id('a', -1, 'x')
