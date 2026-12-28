import argparse
from getpass import getpass
import json
from pathlib import Path
from time import perf_counter

from eka.infrastructure.postgres.database_config import connect_database
from eka.embeddings.document_embedding import embed_artifact
from eka.infrastructure.aws.document_persistence import build_persisted_batch
from eka.embeddings.embedding_repository import ModelSpec
from eka.infrastructure.ml.local_embedding_provider import LocalEmbeddingProvider
from eka.infrastructure.postgres.postgres_document_repository import PostgresDocumentRepository
from eka.infrastructure.postgres.postgres_embedding_repository import PostgresEmbeddingRepository
from scripts.evaluate_embeddings import DOCUMENTS, QUERIES
from eka.embeddings.vector_math import cosine_similarity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--output', type=Path, default=Path('reports/pgvector_retrieval.json'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('report exists; choose a new output path')
    password = getpass('PostgreSQL eka_app password: ')
    def connect():
        return connect_database(password=password)
    provider = LocalEmbeddingProvider(revision=args.revision, local_files_only=True)
    model = ModelSpec(provider.model_id, 'local', provider.dimensions, True)
    # Use actual P7 artifact construction, with a local fixture source, not S3.
    docs = [{'title': key, 'content': text, 'word_count': len(text.split())}
            for key, text in DOCUMENTS.items()]
    artifact = build_persisted_batch('local-benchmark', 'incoming/p93.json', {
        'documents': docs, 'stats': {'total': len(docs), 'unique': len(docs), 'duplicates': 0}})
    records = embed_artifact(artifact, provider, batch_size=8)
    queries = provider.embed([query for query, _ in QUERIES])
    PostgresDocumentRepository(connect).save_artifact(artifact)
    repo = PostgresEmbeddingRepository(connect)
    repo.save(model, records)
    labels = {doc['document_id']: doc['title'] for doc in artifact['documents']}
    ids = [rec.chunk_id for rec in records]
    results = []
    for (query, expected), vector in zip(QUERIES, queries, strict=True):
        query32 = model.vector(vector)
        baseline = sorted([(rec.chunk_id, cosine_similarity(query32, model.vector(rec.embedding)))
                           for rec in records], key=lambda row: (-row[1], row[0]))
        start = perf_counter()
        hits = repo.search(model, vector, len(records), chunk_ids=ids)
        elapsed = (perf_counter()-start)*1000
        if [h.chunk_id for h in hits] != [cid for cid, _ in baseline]:
            raise RuntimeError('ranking differs from Python baseline; inspect score ties')
        error = max(abs(h.similarity-score) for h, (_,score) in zip(hits,baseline,strict=True))
        if error > 1e-5:
            raise RuntimeError('score differs from Python baseline')
        ranking = [{'id': labels[h.document_id], 'chunk_id': h.chunk_id, 'score': h.similarity} for h in hits]
        rank = next(i for i, row in enumerate(ranking,1) if row['id'] == expected)
        results.append({'query': query, 'expected': expected, 'rank': rank, 'ranking': ranking,
                        'max_score_error': error, 'python_ranking_match': True,
                        'repository_latency_ms': elapsed})
    with connect() as conn:
        extension = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
    n = len(results)
    report = {'model_id': model.model_id, 'dimensions': model.dimensions,
              'pgvector_extension': extension, 'documents': DOCUMENTS, 'query_count': n,
              'hit_rate_at_1': sum(r['rank']==1 for r in results)/n,
              'hit_rate_at_3': sum(r['rank']<=3 for r in results)/n,
              'mrr': sum(1/r['rank'] for r in results)/n, 'results': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(report,file,ensure_ascii=False,indent=2)
        file.write('\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('PGVECTOR RETRIEVAL VALIDATION PASSED')


if __name__ == '__main__':
    main()
