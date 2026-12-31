import argparse
from contextlib import ExitStack
from dataclasses import asdict
from decimal import Decimal
from getpass import getpass
import json
from pathlib import Path

from eka.application.rag_factory import build_rag_service
from eka.application.rag_models import RAGConfig, RAGExecutionError
from eka.context.token_counter import WordCounter
from eka.generation.generation_cost import TokenPricing
from eka.generation.generation_models import GenerationResult, TokenUsage
from eka.retrieval.retrieval_adapters import LexicalRetrieverAdapter, DenseRetrieverAdapter
from scripts.evaluate_hybrid_retrieval import build_benchmark_fixture
from eka.generation.generation_errors import GenerationError

DOCS = {'s3': 'Amazon S3 stores objects in buckets.',
        'iam': 'Uploading objects to S3 requires s3:PutObject permission.'}
CASES = [('direct', 'What does Amazon S3 store?', 'ANSWERED', 'Amazon S3 stores objects in buckets.', 's3'),
         ('identifier', 'Which permission uploads objects to S3?', 'ANSWERED', 's3:PutObject', 'iam'),
         ('unanswerable', 'What is the annual revenue of this company?', 'INSUFFICIENT_EVIDENCE', None, None)]


class FakeProvider:
    def generate(self, request, config):
        payload = json.loads(request.messages[1].content)
        case = next(c for c in CASES if c[1] == payload['question'])
        matching = [e['source_id'] for e in payload['evidence'] if case[4] and e['content'] == DOCS[case[4]]]
        answer = dict(status='ANSWERED', answer=case[3], citations=matching[:1]) if matching else dict(status='INSUFFICIENT_EVIDENCE', answer=None, citations=[])
        return GenerationResult('synthetic', request.request_digest, json.dumps(answer), 'end_turn',
                                TokenUsage(180, 25, 205), 0, None, 180, 'synthetic')


def evaluate(service, labels, mode):
    rows = []
    for name, question, expected, _, label in CASES:
        try:
            result = service.answer(question)
        except RAGExecutionError as exc:
            row = dict(
                case=name,
                error=exc.code,
                stage=exc.stage,
                request_id=exc.request_id,
                telemetry=asdict(exc.telemetry),
            )

            cause = exc.__cause__

            if isinstance(cause, GenerationError):
                row.update(
                    provider_error_code=cause.provider_error_code,
                    http_status=cause.http_status,
                    operation=cause.operation,
                    preflight_strategy=cause.preflight_strategy,
                    provider_request_id=cause.request_id,
                    stop_reason=cause.stop_reason,
                )

            rows.append(row)
            break
        cited = sorted({labels[s.chunk_id] for _, sources in result.sources for s in sources})
        rows.append(dict(case=name, expected_status=expected, status=result.status.value,
                         answer=result.answer, cited_labels=cited, abstention_reason=result.abstention_reason,
                         status_match=result.status.value == expected,
                         expected_source_match=(label in cited if label else not cited),
                         request_digest=result.request_digest, template_digest=result.template_digest,
                         model_id=result.model_id, preflight_strategy=result.preflight_strategy,
                         telemetry=asdict(result.telemetry)))
    return dict(mode=mode, passed=len(rows)==len(CASES) and all(r.get('status_match') and r.get('expected_source_match') for r in rows),
                groundedness_evaluated=False, pricing_assumption_usd_per_million={'input':'0.035','output':'0.14'},
                limitations='Curated public fixture; simulated answers are scripted; source match is not entailment. No production ACL or SLA assessment.', results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--postgres', action='store_true')
    parser.add_argument('--run', action='store_true', help='Enable at most three paid Converse attempts')
    parser.add_argument('--revision')
    parser.add_argument('--reranker-revision')
    parser.add_argument('--profile', default='eka-dev')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): parser.error('choose a new output path')
    if (args.postgres and not args.revision) or ((args.run or args.reranker_revision) and not args.postgres):
        parser.error('PostgreSQL requires revision; live and reranking require PostgreSQL')
    artifact, catalog, labels = build_benchmark_fixture(DOCS, prefix='p114-rag')
    provider = FakeProvider()
    pricing = TokenPricing(Decimal('0.035'), Decimal('0.14'))
    with ExitStack() as stack:
        retrievers = {'bm25': LexicalRetrieverAdapter.from_bm25(catalog)}
        scorer = None
        if args.postgres:
            from eka.infrastructure.postgres.database_config import connect_database
            from eka.infrastructure.postgres.postgres_document_repository import PostgresDocumentRepository
            from eka.infrastructure.postgres.postgres_embedding_repository import PostgresEmbeddingRepository
            from eka.infrastructure.postgres.postgres_lexical_repository import PostgresLexicalRepository
            from eka.infrastructure.ml.local_embedding_provider import LocalEmbeddingProvider
            from eka.embeddings.document_embedding import embed_artifact
            from eka.embeddings.embedding_repository import ModelSpec
            password = getpass('PostgreSQL eka_app password: ')
            def connect(): return connect_database(password=password)
            conn = stack.enter_context(connect()); conn.autocommit = True
            if conn.execute('SELECT current_user').fetchone()[0] != 'eka_app':
                raise RuntimeError('expected application role')
            embedder = LocalEmbeddingProvider(revision=args.revision, local_files_only=True)
            model = ModelSpec(embedder.model_id, 'local', embedder.dimensions, True)
            PostgresDocumentRepository(connect).save_artifact(artifact)
            repo = PostgresEmbeddingRepository(connect)
            repo.save(model, embed_artifact(artifact, embedder))
            retrievers = {'fts': LexicalRetrieverAdapter.from_postgres_fts(PostgresLexicalRepository(conn), catalog),
                          'dense': DenseRetrieverAdapter(embedder, repo, model, catalog)}
            if args.reranker_revision:
                from eka.infrastructure.ml.local_reranker_provider import LocalRerankerProvider
                scorer = LocalRerankerProvider(revision=args.reranker_revision, local_files_only=True)
        if args.run:
            import boto3
            from botocore.config import Config
            from eka.infrastructure.aws.bedrock_llm_provider import BedrockLLMProvider
            client = boto3.Session(profile_name=args.profile, region_name='us-east-1').client('bedrock-runtime', config=Config(connect_timeout=5, read_timeout=30, retries={'mode':'standard','total_max_attempts':1}))
            provider = BedrockLLMProvider(client, max_requests=len(CASES), max_input_tokens=4096, preflight_strategy='estimated')
        service = build_rag_service(retrievers, provider, WordCounter(), counter_id='word_proxy',
                                    config=RAGConfig(), pricing=pricing, reranker_provider=scorer)
        report = evaluate(service, labels, 'live' if args.run else 'postgres_simulated' if args.postgres else 'offline_simulated')
        report['configuration'] = dict(revision=args.revision, reranker_revision=args.reranker_revision, **asdict(RAGConfig()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, default=str, allow_nan=False); f.write('\n')
    print('RAG SMOKE', 'PASSED' if report['passed'] else 'FAILED', args.output)
    if not report['passed']: raise SystemExit(1)


if __name__ == '__main__': main()
