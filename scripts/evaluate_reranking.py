import argparse
import hashlib
import json
from dataclasses import asdict
from getpass import getpass
from pathlib import Path
from time import perf_counter

from eka.retrieval.hybrid_retriever import HybridRetriever
from eka.infrastructure.ml.local_reranker_provider import LocalRerankerProvider
from eka.reranking.reranking_retriever import RerankingRetriever
from eka.retrieval.retrieval_adapters import DenseRetrieverAdapter, LexicalRetrieverAdapter
from eka.evaluation.retrieval_metrics import (
    hit_at_k, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank_at_k,
)
from scripts.evaluate_hybrid_retrieval import (
    build_benchmark_fixture, validate_queries, summarize,
)

ROOT = Path(__file__).resolve().parents[1]
FINAL_K = 5
DEPTHS = (5, 10, 20)


def evaluate(hybrids, provider, labels, queries):
    """Reuse the exact same ordered candidate list for each paired comparison."""
    experiments = {f'{kind}_{depth}': [] for depth in DEPTHS
                   for kind in ('rrf', 'cross_encoder')}
    engines = {depth: RerankingRetriever(hybrids[10 if depth <= 10 else 20],
                                        provider, candidate_k=depth)
               for depth in DEPTHS}
    for item in queries:
        query = item['query']
        relevance = item['relevance']
        relevant = {label for label, grade in relevance.items() if grade > 0}
        pools = {}
        for source_depth in (10, 20):
            start = perf_counter()
            pool = hybrids[source_depth].search(query, top_k=source_depth)
            pools[source_depth] = (pool, (perf_counter() - start) * 1000)
        for depth in DEPTHS:
            pool, retrieval_ms = pools[10 if depth <= 10 else 20]
            candidates = pool[:depth]
            candidate_labels = [labels[hit.chunk_id] for hit in candidates]
            candidate_recall = recall_at_k(candidate_labels, relevant, depth)
            start = perf_counter()
            ranked = engines[depth].rerank(query, candidates, top_k=FINAL_K)
            rerank_ms = (perf_counter() - start) * 1000
            for kind, hits, extra in (
                ('rrf', candidates[:FINAL_K], 0.0),
                ('cross_encoder', ranked, rerank_ms),
            ):
                ids = [labels[hit.chunk_id] for hit in hits]
                details = []
                for rank, hit in enumerate(hits, 1):
                    original = hit.candidate if kind == 'cross_encoder' else hit
                    details.append(dict(label=labels[hit.chunk_id], rank=rank,
                                        candidate=asdict(original),
                                        original_rank=hit.original_rank if kind == 'cross_encoder' else rank,
                                        reranker_score=hit.reranker_score if kind == 'cross_encoder' else None))
                experiments[f'{kind}_{depth}'].append({
                    'query_id': item['query_id'], 'category': item['category'],
                    'query': query, 'relevance': relevance,
                    'candidate_labels': candidate_labels,
                    'candidate_recall': candidate_recall,
                    'candidate_count': len(candidates),
                    'pairs_scored': len(candidates) if kind == 'cross_encoder' else 0,
                    'retrieved': details,
                    'precision': precision_at_k(ids, relevant, FINAL_K),
                    'recall': recall_at_k(ids, relevant, FINAL_K),
                    'hit_rate': hit_at_k(ids, relevant, FINAL_K),
                    'mrr': reciprocal_rank_at_k(ids, relevant, FINAL_K),
                    'ndcg': ndcg_at_k(ids, relevance, FINAL_K),
                    'retrieval_ms': retrieval_ms, 'reranking_ms': extra,
                    'latency_ms': retrieval_ms + extra,
                })
    def aggregate(rows):
        from statistics import mean, median
        from math import ceil
        result = summarize(rows)
        result['candidate_recall'] = mean(r['candidate_recall'] for r in rows)
        result['pairs_scored'] = sum(r['pairs_scored'] for r in rows)
        for field in ('retrieval_ms', 'reranking_ms'):
            values = sorted(r[field] for r in rows)
            result[field + '_p50'] = median(values)
            result[field + '_p95'] = values[ceil(.95 * len(values)) - 1]
        return result
    return {name: {'overall': aggregate(rows), 'results': rows,
                   'by_category': {cat: aggregate([r for r in rows if r['category'] == cat])
                                   for cat in sorted({r['category'] for r in rows})}}
            for name, rows in experiments.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', required=True, help='Embedding model commit SHA')
    parser.add_argument('--reranker-revision', required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/reranking.json')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error('report exists; pass --overwrite explicitly')
    corpus_bytes = (ROOT / 'datasets/aws_retrieval_corpus.json').read_bytes()
    queries_bytes = (ROOT / 'datasets/aws_retrieval_queries.json').read_bytes()
    documents = json.loads(corpus_bytes)['documents']
    queries = json.loads(queries_bytes)['queries']
    artifact, catalog, labels = build_benchmark_fixture(documents)
    validate_queries(queries, documents)
    from eka.infrastructure.postgres.database_config import connect_database
    from eka.embeddings.document_embedding import embed_artifact
    from eka.embeddings.embedding_repository import ModelSpec
    from eka.infrastructure.ml.local_embedding_provider import LocalEmbeddingProvider
    from eka.infrastructure.postgres.postgres_document_repository import PostgresDocumentRepository
    from eka.infrastructure.postgres.postgres_embedding_repository import PostgresEmbeddingRepository
    from eka.infrastructure.postgres.postgres_lexical_repository import PostgresLexicalRepository

    password = getpass('PostgreSQL eka_app password: ')
    def connect():
        return connect_database(password=password)
    with connect() as conn:
        role, database = conn.execute('SELECT current_user, current_database()').fetchone()
        if role != 'eka_app':
            raise RuntimeError('expected eka_app role')
        extension = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
        if extension is None:
            raise RuntimeError('pgvector extension missing')
    start = perf_counter()
    embedder = LocalEmbeddingProvider(revision=args.revision, local_files_only=True)
    reranker = LocalRerankerProvider(revision=args.reranker_revision, batch_size=4,
                                     max_length=512, local_files_only=True)
    load_ms = (perf_counter() - start) * 1000
    model = ModelSpec(embedder.model_id, 'local', embedder.dimensions, True)
    start = perf_counter()
    records = embed_artifact(artifact, embedder, batch_size=8)
    if len(records) != len(catalog) or {r.chunk_id for r in records} != set(catalog):
        raise RuntimeError('fixture embedding coverage mismatch')
    PostgresDocumentRepository(connect).save_artifact(artifact)
    repo = PostgresEmbeddingRepository(connect)
    repo.save(model, records)
    with connect() as conn:
        count = conn.execute('SELECT count(*) FROM public.embeddings WHERE model_id=%s AND dimensions=%s AND chunk_id=ANY(%s::text[])',
                             (model.model_id, model.dimensions, list(catalog))).fetchone()[0]
    if count != len(catalog):
        raise RuntimeError('persisted coverage mismatch')
    indexing_ms = (perf_counter() - start) * 1000
    with connect() as conn:
        conn.autocommit = True
        fts = LexicalRetrieverAdapter.from_postgres_fts(PostgresLexicalRepository(conn), catalog)
        dense = DenseRetrieverAdapter(embedder, repo, model, catalog)
        hybrids = {depth: HybridRetriever({'fts': fts, 'dense': dense}, candidate_k=depth)
                   for depth in (10, 20)}
        # Warm-up excluded from timing; use real query and candidates.
        warm = hybrids[20].search(queries[0]['query'], top_k=20)
        if warm:
            reranker.score(queries[0]['query'], [h.content for h in warm])
        experiments = evaluate(hybrids, reranker, labels, queries)
    report = dict(schema_version=1, document_count=len(documents), query_count=len(queries),
                  top_k=FINAL_K, embedding_model_id=model.model_id, reranker_model_id=reranker.model_id,
                  batch_size=4, max_length=512, rrf_k=60, device='cpu',
                  corpus_sha256=hashlib.sha256(corpus_bytes).hexdigest(),
                  queries_sha256=hashlib.sha256(queries_bytes).hexdigest(),
                  pgvector_extension=extension[0], database_role=role, indexed_embeddings=count,
                  model_loading_ms=load_ms, indexing_ms=indexing_ms,
                  timing='One sequential sample per query; warmed models; shared retrieval time within paired comparisons; sum of measured retrieval and reranking, not full request SLA.',
                  scope='Public fixture chunk IDs; not user authorization', experiments=experiments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w' if args.overwrite else 'x', encoding='utf-8') as file:
        json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write('\n')
    for name, result in experiments.items():
        m = result['overall']
        print(f"{name}: recall={m['recall']:.6f} mrr={m['mrr']:.6f} ndcg={m['ndcg']:.6f} candidate_recall={m['candidate_recall']:.6f} p95={m['latency_p95_ms']:.3f} ms")
    print(f'RERANKING BENCHMARK COMPLETED: {args.output}')


if __name__ == '__main__':
    main()
