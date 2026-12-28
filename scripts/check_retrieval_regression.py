"""Compare paired reranking experiments without treating timing as correctness."""
import argparse
import json
import math
from pathlib import Path

CONFIG = ('schema_version', 'document_count', 'query_count', 'top_k',
          'embedding_model_id', 'reranker_model_id', 'batch_size', 'max_length',
          'rrf_k', 'device', 'corpus_sha256', 'queries_sha256', 'pgvector_extension')
METRICS = ('precision', 'recall', 'hit_rate', 'mrr', 'ndcg', 'candidate_recall')


def compare(before, after):
    errors = []
    def equal(label, left, right):
        if left != right:
            errors.append(f'{label}: {left!r} != {right!r}')
    def close(label, left, right, tolerance=1e-12):
        if not math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance):
            errors.append(f'{label}: {left!r} != {right!r}')
    for key in CONFIG:
        equal(key, before[key], after[key])
    equal('experiment names', set(before['experiments']), set(after['experiments']))
    for name in before['experiments'].keys() & after['experiments'].keys():
        a, b = before['experiments'][name], after['experiments'][name]
        for key in METRICS:
            close(f'{name}/overall/{key}', a['overall'][key], b['overall'][key])
        equal(f'{name}/pairs_scored', a['overall']['pairs_scored'], b['overall']['pairs_scored'])
        equal(f'{name}/query count', len(a['results']), len(b['results']))
        for x, y in zip(a['results'], b['results']):
            prefix = f'{name}/{x["query_id"]}'
            for key in ('query_id', 'query', 'category', 'relevance', 'candidate_labels', 'candidate_count', 'pairs_scored'):
                equal(f'{prefix}/{key}', x[key], y[key])
            for key in METRICS:
                close(f'{prefix}/{key}', x[key], y[key])
            def signature(rows):
                return [(h['label'], h['rank'], h['original_rank'], h['candidate']['chunk_id'], h['candidate']['document_id']) for h in rows]
            equal(f'{prefix}/ranked results', signature(x['retrieved']), signature(y['retrieved']))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    before = json.loads(args.baseline.read_text(encoding='utf-8'))
    after = json.loads(args.candidate.read_text(encoding='utf-8'))
    errors = compare(before, after)
    if errors:
        for error in errors:
            print(error)
        raise SystemExit('RETRIEVAL REGRESSION DETECTED')
    print('RETRIEVAL REGRESSION VALIDATION PASSED (configuration, rankings and quality metrics; timings excluded)')


if __name__ == '__main__':
    main()
