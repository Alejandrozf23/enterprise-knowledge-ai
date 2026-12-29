"""Replay frozen retrieval rankings; measure context selection without inference."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from eka.context.context_assembler import ContextAssembler
from eka.context.token_counter import WordCounter
from eka.evaluation.context_metrics import context_metrics
from eka.evaluation.evaluation_dataset import load_dataset
from eka.retrieval.retrieval_models import ChunkMetadata


def evaluate(dataset, report, budgets):
    corpus, queries, qrels, digests = load_dataset(dataset)
    if report['digests'] != digests:
        raise ValueError('Retrieval report dataset mismatch')
    if report['split'] == 'test':
        raise ValueError('Use dev/validation for context strategy development')
    expected = {q['query_id']: q for q in queries if q['split'] == report['split']}
    if not expected:
        raise ValueError('Unknown split')
    if report['relevance_threshold'] != 2:
        raise ValueError('Unexpected relevance threshold')
    assembler = ContextAssembler(WordCounter())
    experiments = {}
    for name, experiment in report['experiments'].items():
        rows = experiment['results']
        if len(rows) != len(expected) or {r['query_id'] for r in rows} != expected.keys():
            raise ValueError('Incomplete or duplicate query results')
        for budget in budgets:
            results = []
            for row in rows:
                qid = row['query_id']
                ranking = row['ranking']
                if len(set(ranking)) != len(ranking) or not set(ranking) <= corpus.keys():
                    raise ValueError('Invalid ranking')
                candidates = [ChunkMetadata(i, i, corpus[i]) for i in ranking]
                start = perf_counter()
                bundle = assembler.assemble(candidates, token_budget=budget)
                elapsed = (perf_counter() - start) * 1000
                relevant = {i for i, grade in qrels[qid].items() if grade >= 2}
                metrics = context_metrics(bundle, relevant, set(ranking))
                decoded = [json.loads(block) for block in bundle.context.split('\n\n')] if bundle.context else []
                integrity = [d['source_id'] for d in decoded] == list(bundle.source_map) and all(
                    d['content'] == corpus[d['chunk_id']] for d in decoded)
                results.append(dict(query_id=qid, answerable=expected[qid]['answerable'],
                                    status=bundle.status, selected=list(bundle.source_map),
                                    selected_chunks=[s.chunk_id for e in bundle.evidence for s in e.sources],
                                    latency_ms=elapsed, reference_integrity=integrity, **metrics))
            summary = {}
            for metric in ('context_precision', 'context_recall', 'evidence_retention', 'budget_utilization', 'duplicate_rate'):
                values = [r[metric] for r in results if r[metric] is not None and (metric != 'context_precision' or r['answerable'])]
                summary[metric] = mean(values) if values else None
            times = sorted(r['latency_ms'] for r in results)
            summary.update(latency_p50_ms=median(times), latency_p95_ms=times[math.ceil(.95*len(times))-1],
                           budget_overflow_count=sum(r['budget_overflow'] for r in results),
                           reference_integrity_count=sum(r['reference_integrity'] for r in results),
                           query_count=len(results))
            experiments[f'{name}:{budget}'] = {'summary': summary, 'results': results}
    return {'schema_version': 1, 'split': report['split'], 'digests': digests,
            'counter': 'whitespace_word_proxy', 'strategy': 'rank_first_skip',
            'limitations': ['Frozen rankings, no retrieval latency', 'Document IDs act as chunk IDs in fixture',
                            'Coverage is chunk-level proxy, not semantic answerability', 'Small curated dataset'],
            'experiments': experiments}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='datasets/retrieval_v2')
    p.add_argument('--retrieval-report', default='reports/advanced_retrieval_validation.json')
    p.add_argument('--budgets', nargs='+', type=int, default=[24, 48, 96])
    p.add_argument('--output', default='reports/context_assembly.json')
    args = p.parse_args()
    report = evaluate(args.dataset, json.loads(Path(args.retrieval_report).read_text(encoding='utf-8')), args.budgets)
    for name, experiment in report['experiments'].items():
        print(name, experiment['summary'])
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print('CONTEXT ASSEMBLY EVALUATION COMPLETED:', path)


if __name__ == '__main__':
    main()
