import json
import pytest
from eka.prompting.prompt_models import AnswerStatus
from eka.prompting.response_contract import validate_generated_answer as validate


@pytest.mark.parametrize('answer,citations', [('  answer  ',['S1']),('answer',['S2','S1'])])
def test_answer(answer,citations):
    result = validate(json.dumps(dict(status='ANSWERED',answer=answer,citations=citations)),('S1','S2'))
    assert result.status is AnswerStatus.ANSWERED
    assert result.answer == answer
    assert result.citations == tuple(citations)


def test_abstain():
    assert validate('{"status":"INSUFFICIENT_EVIDENCE","answer":null,"citations":[]}',()).status is AnswerStatus.INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize('raw', ['{','[]','null','{}','{"status":"ANSWERED","status":"ANSWERED","answer":"a","citations":["S1"]}',
    '{"status":"ANSWERED","answer":NaN,"citations":["S1"]}', '{"status":"ANSWERED","answer":Infinity,"citations":["S1"]}',
    '{"status":"ANSWERED","answer":"\\ud800","citations":["S1"]}'])
def test_bad_json(raw):
    with pytest.raises(ValueError):
        validate(raw,('S1',))


@pytest.mark.parametrize('status,answer,citations', [('UNKNOWN',None,[]),('ANSWERED','a',[]),('ANSWERED','a',['S9']),('ANSWERED','a',['S1','S1']),('ANSWERED',' ',['S1']),('ANSWERED',True,['S1']),('ANSWERED',None,['S1']),('ANSWERED','a','S1'),('ANSWERED','a',[1]),('ANSWERED','a',['']),('INSUFFICIENT_EVIDENCE','a',[]),('INSUFFICIENT_EVIDENCE',None,['S1'])])
def test_invalid_contract(status,answer,citations):
    with pytest.raises(ValueError):
        validate(json.dumps(dict(status=status,answer=answer,citations=citations)),('S1',))


def test_size_and_type():
    with pytest.raises(TypeError):
        validate(None,())
    with pytest.raises(ValueError,match='too large'):
        validate('é'*10,(),max_bytes=15)
    with pytest.raises(ValueError):
        validate('{}',('S1','S1'))
