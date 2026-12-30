"""Replay frozen retrieval rankings without inference or database access."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from statistics import mean

from eka.context.context_assembler import ContextAssembler
from eka.context.token_counter import WordCounter
from eka.evaluation.evaluation_dataset import load_dataset
from eka.prompting.prompt_builder import PromptBuilder
from eka.prompting.response_contract import validate_generated_answer
from eka.retrieval.retrieval_models import ChunkMetadata


def evaluate(dataset, report, evidence_budget=24, window=512):
    corpus, queries, _, digests = load_dataset(dataset)
    if report['digests'] != digests or report['split'] not in ('dev', 'validation'):
        raise ValueError('Dataset mismatch or held-out split')
    expected = {q['query_id']: q for q in queries if q['split'] == report['split']}
    counter = WordCounter()
    assembler = ContextAssembler(counter)
    builder = PromptBuilder(counter, counter_id='whitespace_word_proxy')
    experiments = {}
    for name, experiment in report['experiments'].items():
        rows = experiment['results']
        if len(rows) != len(expected) or {r['query_id'] for r in rows} != expected.keys():
            raise ValueError('Invalid query coverage')
        results = []
        for row in rows:
            qid, ranking = row['query_id'], row['ranking']
            if len(set(ranking)) != len(ranking) or not set(ranking) <= corpus.keys():
                raise ValueError('Invalid ranking')
            bundle = assembler.assemble([ChunkMetadata(i, i, corpus[i]) for i in ranking], token_budget=evidence_budget)
            if bundle.status != 'READY':
                results.append(dict(query_id=qid, status=bundle.status, generation_required=False))
                continue
            kwargs = dict(context_window=window, reserved_output_tokens=64, safety_margin=16)
            start = perf_counter()
            request = builder.build(expected[qid]['query'], bundle, **kwargs)
            elapsed = (perf_counter() - start) * 1000
            payload = json.loads(request.messages[1].content)
            integrity = tuple(x['source_id'] for x in payload['evidence']) == request.allowed_sources and all(x['content'] == corpus[x['chunk_id']] for x in payload['evidence']) and dict(request.provenance) == bundle.source_map
            deterministic = request == builder.build(expected[qid]['query'], bundle, **kwargs)
            overflow = request.estimated_input_tokens + request.reserved_output_tokens + request.safety_margin > window
            # Synthetic contract checks, never a claim of generated correctness.
            validate_generated_answer('{"status":"INSUFFICIENT_EVIDENCE","answer":null,"citations":[]}', request.allowed_sources)
            try:
                validate_generated_answer('{"status":"ANSWERED","answer":"test","citations":["UNKNOWN"]}', request.allowed_sources)
            except ValueError:
                rejected = True
            else:
                rejected = False
            if not integrity or not deterministic or overflow or not rejected:
                raise AssertionError('Prompt regression')
            results.append(dict(query_id=qid, status='BUILT', generation_required=True,
                                input_proxy=request.estimated_input_tokens, reference_integrity=integrity,
                                deterministic=deterministic, overflow=overflow, invalid_citation_rejected=rejected,
                                template_digest=request.template_digest, request_digest=request.request_digest,
                                latency_ms=elapsed))
        built = [r for r in results if r['status'] == 'BUILT']
        times = sorted(r['latency_ms'] for r in built)
        experiments[name] = dict(summary=dict(query_count=len(results), built=len(built),
            no_evidence=len(results)-len(built), budget_overflow_count=sum(r['overflow'] for r in built),
            reference_integrity_count=sum(r['reference_integrity'] for r in built),
            deterministic_count=sum(r['deterministic'] for r in built),
            invalid_citation_rejection_count=sum(r['invalid_citation_rejected'] for r in built),
            mean_input_proxy=mean(r['input_proxy'] for r in built) if built else None,
            latency_p95_ms=times[math.ceil(.95*len(times))-1] if times else None), results=results)
    return dict(schema_version=1, split=report['split'], digests=digests, counter='whitespace_word_proxy',
                evidence_budget=evidence_budget, context_window=window, experiments=experiments,
                limitations=['Offline construction only', 'Proxy units, not model tokens', 'No LLM or semantic validation'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='datasets/retrieval_v2')
    p.add_argument('--retrieval-report', default='reports/advanced_retrieval_validation.json')
    p.add_argument('--evidence-budget', type=int, default=24)
    p.add_argument('--output', default='reports/prompt_construction.json')
    args = p.parse_args()
    report = evaluate(args.dataset, json.loads(Path(args.retrieval_report).read_text(encoding='utf-8')), args.evidence_budget)
    for name, experiment in report['experiments'].items():
        print(name, experiment['summary'])
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print('PROMPT CONSTRUCTION EVALUATION COMPLETED:', path)


if __name__ == '__main__':
    main()
