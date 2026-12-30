import json

from eka.prompting.prompt_models import AnswerStatus, GeneratedAnswer


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError('Nonstandard JSON constant')


def validate_generated_answer(raw_response: str, allowed_sources: tuple[str, ...], *,
                              max_bytes: int = 65536) -> GeneratedAnswer:
    if not isinstance(raw_response, str):
        raise TypeError('raw_response must be a string')
    if type(max_bytes) is not int:
        raise TypeError('max_bytes must be an integer')
    if max_bytes <= 0:
        raise ValueError('max_bytes must be positive')
    if len(raw_response) > max_bytes or len(raw_response.encode('utf-8')) > max_bytes:
        raise ValueError('Response too large')
    if not isinstance(allowed_sources, tuple) or any(not isinstance(s, str) or not s.strip() for s in allowed_sources):
        raise ValueError('Invalid authorized sources')
    if len(set(allowed_sources)) != len(allowed_sources):
        raise ValueError('Duplicate authorized sources')
    try:
        response = json.loads(raw_response, object_pairs_hook=_unique_object,
                              parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError('JSON nesting too deep') from exc
    if not isinstance(response, dict) or set(response) != {'status', 'answer', 'citations'}:
        raise ValueError('Invalid response fields')
    status = AnswerStatus(response['status'])
    answer, citations = response['answer'], response['citations']
    if not isinstance(citations, list):
        raise ValueError('citations must be a list')
    authorized, seen = set(allowed_sources), set()
    for citation in citations:
        if not isinstance(citation, str) or not citation.strip() or citation in seen or citation not in authorized:
            raise ValueError('Invalid, duplicate or unauthorized citation')
        seen.add(citation)
    if status == AnswerStatus.ANSWERED:
        if not isinstance(answer, str) or not answer.strip() or not citations:
            raise ValueError('ANSWERED requires answer and citations')
    elif answer is not None or citations:
        raise ValueError('Abstention requires null answer and no citations')
    # Reject escaped lone surrogates that cannot be transported as UTF-8.
    if answer is not None:
        answer.encode('utf-8')
    return GeneratedAnswer(status, answer, tuple(citations))
