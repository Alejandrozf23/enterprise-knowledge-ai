"""Opt-in real PostgreSQL/pgvector integration; synthetic inference, no AWS."""

import os
from uuid import uuid4

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("EKA_FTS_TEST_DSN"),
    reason="Explicit PostgreSQL integration DSN required",
)


def test_real_scoped_fts_dense_and_hybrid():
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
    marker = "p103guard" + tag
    docs = {"allowed": f"{marker} permission", "other": "Lambda executes functions.",
            "excluded": f"{marker} {marker} permission"}
    artifact, catalog, labels = build_benchmark_fixture(docs, prefix=f"p103 ci {tag}")
    ids = {label: cid for cid, label in labels.items()}
    allowed = {cid: meta for cid, meta in catalog.items() if cid != ids["excluded"]}

    class Provider:
        model_id = "p103-ci:" + tag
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
        for name, lexical in (("fts", fts), ("bm25", bm25)):
            engine = HybridRetriever({name: lexical, "dense": dense}, candidate_k=2)
            hits = engine.search(marker, top_k=2)
            assert [h.chunk_id for h in hits] == [ids["allowed"], ids["other"]]
            assert hits[0].document_id == catalog[ids["allowed"]].document_id
            assert hits[0].score == pytest.approx(2/61)
            assert {c.retriever for c in hits[0].contributions} == {name, "dense"}
            assert ids["excluded"] not in {h.chunk_id for h in hits}
