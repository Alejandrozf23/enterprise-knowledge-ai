import json
from hashlib import sha256
from dataclasses import asdict

from eka.context.context_models import ContextBundle, Source
from eka.context.token_budget import nonnegative
from eka.context.token_counter import TokenCounter, count_checked
from eka.prompting.prompt_models import PromptMessage, PromptRequest
from eka.prompting.prompt_templates import PROMPT_VERSION, SYSTEM_INSTRUCTIONS


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def digest(value):
    return sha256(canonical_json(value).encode('utf-8')).hexdigest()


class PromptBuilder:
    def __init__(self, counter: TokenCounter, *, counter_id: str):
        if not isinstance(counter_id, str) or not counter_id.strip():
            raise ValueError('counter_id must be nonempty')
        self._counter = counter
        self._counter_id = counter_id

    def build(self, question: str, bundle: ContextBundle, *, context_window: int,
              reserved_output_tokens: int, safety_margin: int = 0) -> PromptRequest:
        if not isinstance(question, str):
            raise TypeError('Question must be a string')
        if not question.strip():
            raise ValueError('Empty question')
        if not isinstance(bundle, ContextBundle):
            raise TypeError('Expected ContextBundle')
        for name, value in (('context_window', context_window),
                            ('reserved_output_tokens', reserved_output_tokens),
                            ('safety_margin', safety_margin)):
            nonnegative(value, name)
        if not reserved_output_tokens or context_window <= reserved_output_tokens + safety_margin:
            raise ValueError('Invalid prompt reservations')
        if bundle.status != 'READY':
            raise ValueError('No evidence available; abstain without generation')
        provenance = []
        evidence = []
        seen = set()
        for item in bundle.evidence:
            if not isinstance(item.source_id, str) or not item.source_id.strip() or item.source_id in seen:
                raise ValueError('Invalid or duplicate source ID')
            if not isinstance(item.content, str) or not item.content.strip() or not item.sources:
                raise ValueError('Invalid evidence')
            seen.add(item.source_id)
            sources = tuple(item.sources)
            for source in sources:
                if not isinstance(source, Source) or any(not isinstance(v, str) or not v.strip() for v in (source.document_id, source.chunk_id)):
                    raise ValueError('Invalid provenance')
                if type(source.retrieval_rank) is not int or source.retrieval_rank < 1:
                    raise ValueError('Invalid retrieval rank')
            provenance.append((item.source_id, sources))
            primary = sources[0]
            evidence.append(dict(source_id=item.source_id, document_id=primary.document_id,
                                 chunk_id=primary.chunk_id, content=item.content))
        messages = (PromptMessage('system', SYSTEM_INSTRUCTIONS),
                    PromptMessage('user', canonical_json(dict(question=question.strip(), evidence=evidence))))
        wire = [asdict(message) for message in messages]
        count = count_checked(self._counter, canonical_json(wire))
        if count + reserved_output_tokens + safety_margin > context_window:
            raise ValueError('Prompt budget exceeded')
        template = digest(dict(version=PROMPT_VERSION, instructions=SYSTEM_INSTRUCTIONS))
        request = digest(dict(template_digest=template, messages=wire,
                              provenance=[(key, [asdict(s) for s in sources]) for key, sources in provenance],
                              context_window=context_window, reserved_output_tokens=reserved_output_tokens,
                              safety_margin=safety_margin, counter_id=self._counter_id))
        return PromptRequest(PROMPT_VERSION, messages, tuple(provenance), count,
                             reserved_output_tokens, context_window, safety_margin,
                             self._counter_id, template, request)
