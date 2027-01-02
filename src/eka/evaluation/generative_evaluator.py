"""Offline evaluation of human-annotated claims against exact prompt evidence."""
from eka.context.context_models import Evidence
from eka.evaluation.generative_models import Claim, ClaimAssessment, NLIPair, NLIPrediction, Relation, text_required
from eka.evaluation.generative_metrics import claim_metrics


class GenerativeEvaluator:
    def __init__(self, provider, *, max_pairs=1000):
        if not callable(getattr(provider, 'predict', None)):
            raise TypeError('missing predict')
        if type(max_pairs) is not int or max_pairs <= 0:
            raise ValueError('invalid pair budget')
        self._provider = provider
        self._max_pairs = max_pairs

    def evaluate(self, claims, evidence):
        claims, evidence = tuple(claims), tuple(evidence)
        if any(not isinstance(c, Claim) for c in claims) or any(not isinstance(e, Evidence) for e in evidence):
            raise TypeError('expected Claim and Evidence')
        ids = tuple(e.source_id for e in evidence)
        for e in evidence:
            text_required(e.source_id)
            text_required(e.content)
        if len(set(ids)) != len(ids):
            raise ValueError('duplicate evidence ID')
        if len(claims)*len(evidence) > self._max_pairs:
            raise ValueError('evaluation pair budget exceeded')
        pairs = tuple(NLIPair(e.content, c.text) for c in claims for e in evidence)
        predictions = self._provider.predict(pairs) if pairs else ()
        if not isinstance(predictions, tuple) or len(predictions) != len(pairs) or any(not isinstance(p, NLIPrediction) for p in predictions):
            raise ValueError('invalid provider predictions')
        assessments = []
        for i, claim in enumerate(claims):
            row = tuple(zip(ids, predictions[i*len(ids):(i+1)*len(ids)], strict=True))
            relations = {p.relation for _,p in row}
            # Conservative conflict policy; retain per-source results for review.
            relation = (Relation.CONTRADICTION if Relation.CONTRADICTION in relations else
                        Relation.ENTAILMENT if Relation.ENTAILMENT in relations else Relation.NEUTRAL)
            assessments.append(ClaimAssessment(claim, relation, row))
        return tuple(assessments)

    def summarize(self, claims, evidence):
        return claim_metrics(self.evaluate(claims, evidence))


def evidence_from_request(request, result):
    """Use the exact captured prompt, never retrieve a replacement context.

    Caller must retain the original trusted PromptRequest in an authorized
    evaluation environment. This function does not authorize access or store data.
    """
    import json
    from eka.prompting.prompt_models import PromptRequest, AnswerStatus
    from eka.application.rag_models import RAGResult
    if not isinstance(request, PromptRequest) or not isinstance(result, RAGResult):
        raise TypeError('expected PromptRequest and RAGResult')
    if request.request_digest != result.request_digest or request.template_digest != result.template_digest:
        raise ValueError('request/result mismatch')
    if len(request.messages) != 2 or request.messages[1].role != 'user':
        raise ValueError('unexpected prompt format')
    payload = json.loads(request.messages[1].content)
    provenance = dict(request.provenance)
    items = tuple(Evidence(row['source_id'], row['content'], provenance[row['source_id']]) for row in payload['evidence'])
    if tuple(e.source_id for e in items) != request.allowed_sources:
        raise ValueError('evidence/provenance mismatch')
    for e, row in zip(items, payload['evidence'], strict=True):
        if not e.sources or (e.sources[0].document_id, e.sources[0].chunk_id) != (row['document_id'], row['chunk_id']):
            raise ValueError('evidence identity mismatch')
    if result.status == AnswerStatus.ANSWERED and result.sources != tuple((sid,provenance[sid]) for sid in result.citations):
        raise ValueError('citation provenance mismatch')
    return items
