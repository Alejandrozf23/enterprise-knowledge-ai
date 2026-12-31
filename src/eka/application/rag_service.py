from time import perf_counter
from uuid import uuid4

from eka.application.rag_models import RAGConfig, RAGExecutionError, RAGResult, RAGTelemetry
from eka.application.rag_telemetry import StageTimer
from eka.generation.generation_errors import GenerationError
from eka.generation.generation_models import TokenUsage
from eka.generation.llm_provider import generate_answer
from eka.prompting.prompt_models import AnswerStatus


class RAGService:
    def __init__(self, retriever, assembler, builder, provider, *,
                 config=RAGConfig(), reranker=None, pricing=None, clock=perf_counter):
        if not isinstance(config, RAGConfig):
            raise TypeError('config')
        for obj, method in ((retriever, 'search'), (assembler, 'assemble'),
                            (builder, 'build'), (provider, 'generate')):
            if not callable(getattr(obj, method, None)):
                raise TypeError(f'missing {method}')
        if reranker is not None and not callable(getattr(reranker, 'rerank', None)):
            raise TypeError('missing rerank')
        self._retriever, self._assembler = retriever, assembler
        self._builder, self._provider = builder, provider
        self._config, self._reranker, self._pricing = config, reranker, pricing
        self._clock = clock

    def answer(self, question):
        if not isinstance(question, str):
            raise TypeError('question must be str')
        question = question.strip()
        if not question:
            raise ValueError('empty question')
        request_id = uuid4().hex
        start = self._clock()
        timer = StageTimer(self._clock)
        config = self._config
        candidate_count = selected = calls = 0
        usage = potential = None
        stage = 'retrieval'

        def telemetry():
            return RAGTelemetry(tuple(timer.timings.items()), (self._clock()-start)*1000,
                                candidate_count, selected, calls, usage,
                                self._pricing.estimate(usage) if self._pricing and usage is not None else None,
                                self._pricing.estimate(potential) if self._pricing and potential is not None else None)

        def abstain(reason):
            return RAGResult(request_id, AnswerStatus.INSUFFICIENT_EVIDENCE, None, (), (), reason, telemetry())

        try:
            candidates = timer.run(stage, self._retriever.search, question, top_k=config.candidate_k)
            if not isinstance(candidates, (list, tuple)) or len(candidates) > config.candidate_k:
                raise ValueError('invalid candidate collection')
            candidate_count = len(candidates)
            if not candidates:
                return abstain('no_candidates')
            if self._reranker is not None:
                stage = 'reranking'
                ranked = timer.run(stage, self._reranker.rerank, question, candidates, top_k=config.final_top_k)
                # Reranking may only reorder/subset the original candidates.
                original = {c.chunk_id: (c.document_id, c.content) for c in candidates}
                if (not isinstance(ranked, (list, tuple)) or len(ranked) > config.final_top_k
                        or len({c.chunk_id for c in ranked}) != len(ranked)
                        or any(original.get(c.chunk_id) != (c.document_id, c.content) for c in ranked)):
                    raise ValueError('invalid reranking output')
                candidates = ranked
            else:
                candidates = candidates[:config.final_top_k]
            stage = 'context_assembly'
            bundle = timer.run(stage, self._assembler.assemble, candidates, token_budget=config.evidence_budget)
            selected = len(bundle.evidence)
            if not selected:
                return abstain('no_selected_evidence')
            stage = 'prompt_construction'
            request = timer.run(stage, self._builder.build, question, bundle,
                                context_window=config.context_window,
                                reserved_output_tokens=config.generation.max_output_tokens,
                                safety_margin=config.safety_margin)
            stage = 'generation'
            calls += 1
            # Existing helper validates stop reason, digest, JSON and citations.
            generated = timer.run(stage, generate_answer, self._provider, request, config.generation)
            usage = generated.result.usage
            stage = 'citation_resolution'
            answer = generated.answer
            sources = timer.run(stage, lambda: tuple((sid, dict(request.provenance)[sid]) for sid in answer.citations))
            return RAGResult(request_id, answer.status, answer.answer, answer.citations, sources,
                             'model_abstention' if answer.status == AnswerStatus.INSUFFICIENT_EVIDENCE else None,
                             telemetry(), request.request_digest, request.template_digest,
                             generated.result.model_id, generated.result.preflight_strategy)
        except Exception as exc:
            if isinstance(exc, GenerationError) and stage == 'generation':
                usage = exc.usage
                if exc.potential_input_tokens or exc.potential_output_tokens:
                    potential = TokenUsage(exc.potential_input_tokens, exc.potential_output_tokens,
                                           exc.potential_input_tokens + exc.potential_output_tokens)
                code = exc.code
            else:
                code = type(exc).__name__
            raise RAGExecutionError(request_id, stage, code, telemetry()) from exc
