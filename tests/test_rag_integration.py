"""Opt-in real PostgreSQL/pgvector integration; synthetic inference, no AWS."""

import os
from uuid import uuid4

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("EKA_FTS_TEST_DSN"),
    reason="Explicit PostgreSQL integration DSN required",
)


def test_real_scoped_rag():
    import psycopg
    from eka.embeddings.document_embedding import embed_artifact
    from eka.embeddings.embedding_repository import ModelSpec
    from eka.retrieval.hybrid_retriever import HybridRetriever
    from eka.infrastructure.postgres.postgres_document_repository import PostgresDocumentRepository
    from eka.infrastructure.postgres.postgres_embedding_repository import PostgresEmbeddingRepository
    from eka.infrastructure.postgres.postgres_lexical_repository import PostgresLexicalRepository
    from eka.retrieval.retrieval_adapters import DenseRetrieverAdapter, LexicalRetrieverAdapter
    from scripts.evaluate_hybrid_retrieval import build_benchmark_fixture

    tag = uuid4().hex
    marker = "p114guard" + tag
    docs = {"allowed": f"{marker} permission", "other": "Lambda executes functions.",
            "excluded": f"{marker} {marker} permission"}
    artifact, catalog, labels = build_benchmark_fixture(docs, prefix=f"p114 ci {tag}")
    ids = {label: cid for cid, label in labels.items()}
    allowed = {cid: meta for cid, meta in catalog.items() if cid != ids["excluded"]}

    class Provider:
        model_id = "p114-ci:" + tag
        dimensions = 2
        def embed(self, texts):
            return [[1., 0.] if marker in text else [0., 1.] for text in texts]

    def connect():
        return psycopg.connect(os.environ["EKA_FTS_TEST_DSN"], connect_timeout=5)

    provider = Provider()
    model = ModelSpec(provider.model_id, "synthetic", 2, True)
    PostgresDocumentRepository(connect).save_artifact(artifact)
    vector_repo = PostgresEmbeddingRepository(connect)
    vector_repo.save(model, embed_artifact(artifact, provider))
    dense = DenseRetrieverAdapter(provider, vector_repo, model, allowed)
    bm25 = LexicalRetrieverAdapter.from_bm25(allowed)
    with connect() as conn:
        conn.autocommit = True
        assert conn.execute("SELECT current_user").fetchone()[0] == "eka_app"
        fts_repo = PostgresLexicalRepository(conn)
        # Verify the legacy unscoped behavior still works, then the filter.
        assert ids["excluded"] in {h.document_id for h in fts_repo.search(marker, top_k=100)}
        assert fts_repo.search(marker, chunk_ids=[]) == []
        assert [h.document_id for h in fts_repo.search(marker, chunk_ids=list(allowed))] == [ids["allowed"]]
        fts = LexicalRetrieverAdapter.from_postgres_fts(fts_repo, allowed)
        assert [h.chunk_id for h in fts.search(marker)] == [ids["allowed"]]
        assert [h.chunk_id for h in dense.search(marker, top_k=2)] == [ids["allowed"], ids["other"]]
        from eka.application.rag_factory import build_rag_service
        from eka.context.token_counter import WordCounter
        from eka.generation.generation_models import GenerationResult, TokenUsage
        import json

        class Generator:
            def generate(self, request, config):
                evidence = json.loads(request.messages[1].content)['evidence']
                assert ids['excluded'] not in {e['chunk_id'] for e in evidence}
                sid = next(e['source_id'] for e in evidence if e['chunk_id'] == ids['allowed'])
                return GenerationResult('synthetic', request.request_digest,
                    json.dumps(dict(status='ANSWERED', answer='permission', citations=[sid])),
                    'end_turn', TokenUsage(100, 10, 110), 0, None, 100)

        service = build_rag_service({'fts': fts, 'dense': dense}, Generator(),
                                    WordCounter(), counter_id='word')
        result = service.answer(marker)
        assert result.status == 'ANSWERED'
        assert result.sources[0][1][0].chunk_id == ids['allowed']
        assert result.telemetry.generation_calls == 1
