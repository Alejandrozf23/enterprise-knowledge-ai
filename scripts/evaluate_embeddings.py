"""Small bilingual retrieval smoke benchmark, not a general quality estimate."""
import argparse
import json
from pathlib import Path
from importlib.metadata import version
from eka.infrastructure.ml.local_embedding_provider import LocalEmbeddingProvider
from eka.embeddings.document_embedding import embed_artifact
from eka.embeddings.vector_math import cosine_similarity

DOCUMENTS = {
    's3': 'Amazon S3 provides durable object storage.',
    'lambda': 'AWS Lambda executes functions in response to events.',
    'iam': 'IAM manages users, roles and access permissions.',
    'python': 'Python supports object-oriented programming.',
    'football': 'Football is a popular international sport.',
}
QUERIES = [
    ('¿Cómo almacenar documentos en la nube?', 's3'),
    ('¿Cómo ejecutar código sin administrar servidores?', 'lambda'),
    ('¿Cómo controlar los permisos de acceso?', 'iam'),
    ('¿Qué lenguaje permite programación orientada a objetos?', 'python'),
]


def evaluate(provider):
    # Synthetic artifact using the exact P8.1 contract; IDs are fixture labels.
    artifact = {'schema_version': 1, 'documents': [
        {'document_id': key, 'chunks': [{'chunk_id': key, 'content': text}]}
        for key, text in DOCUMENTS.items()]}
    records = embed_artifact(artifact, provider, batch_size=8)
    queries = provider.embed([query for query, _ in QUERIES])
    results = []
    for (query, expected), vector in zip(QUERIES, queries, strict=True):
        ranking = sorted(({'id': record.chunk_id, 'score': cosine_similarity(vector, record.embedding)}
                          for record in records), key=lambda x: (-x['score'], x['id']))
        rank = next(i for i, row in enumerate(ranking, 1) if row['id'] == expected)
        results.append({'query': query, 'expected': expected, 'rank': rank, 'ranking': ranking})
    n = len(results)
    return {'model_id': provider.model_id, 'dimensions': provider.dimensions,
            'documents': DOCUMENTS, 'query_count': n,
            'hit_rate_at_1': sum(r['rank'] == 1 for r in results)/n,
            'hit_rate_at_3': sum(r['rank'] <= 3 for r in results)/n,
            'mrr': sum(1/r['rank'] for r in results)/n, 'results': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('reports/embeddings.json'))
    args = parser.parse_args()
    provider = LocalEmbeddingProvider(revision=args.revision, local_files_only=args.offline)
    report = evaluate(provider)
    report['versions'] = {name: version(name) for name in ('torch', 'sentence-transformers', 'transformers')}
    report['max_seq_length'] = provider.max_seq_length
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
