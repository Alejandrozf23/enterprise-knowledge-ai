import os

import psycopg
import pytest

from eka.infrastructure.postgres.postgres_lexical_repository import (
    PostgresLexicalRepository,
)


@pytest.fixture
def fts_repository():

    dsn = os.environ.get("EKA_FTS_TEST_DSN")

    if not dsn:
        pytest.skip("EKA_FTS_TEST_DSN not configured")

    with psycopg.connect(dsn) as connection:

        with connection.cursor() as cursor:

            cursor.execute("""
                CREATE TEMP TABLE fts_test_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    search_vector TSVECTOR
                        GENERATED ALWAYS AS (
                            to_tsvector('english', content)
                        ) STORED
                ) ON COMMIT DROP
            """)

            cursor.executemany("""
                INSERT INTO fts_test_chunks
                    (chunk_id, content)
                VALUES (%s, %s)
            """, [
                ("A", "AWS Lambda executes functions"),
                ("B", "IAM manages access permissions"),
                ("C", "s3:PutObject permission"),
                ("D", "s3:GetObject permission"),
            ])

            cursor.execute("""
                CREATE INDEX fts_test_chunks_gin
                ON fts_test_chunks
                USING GIN (search_vector)
            """)

        repository = PostgresLexicalRepository(
            connection,
            schema="pg_temp",
            table="fts_test_chunks",
        )

        yield repository, connection


def test_stemming(fts_repository):

    repository, _ = fts_repository

    hits = repository.search("function")

    assert [hit.document_id for hit in hits] == ["A"]


def test_technical_query(fts_repository):

    repository, _ = fts_repository

    hits = repository.search("s3:PutObject")

    assert [hit.document_id for hit in hits] == ["C"]


def test_unknown_query(fts_repository):

    repository, _ = fts_repository

    assert repository.search("unmatchedwordxyz") == []


def test_stop_word_query(fts_repository):

    repository, _ = fts_repository

    assert repository.search("the and") == []


def test_negative_only_query(fts_repository):

    repository, _ = fts_repository

    assert repository.search("-lambda") == []


def test_top_k(fts_repository):

    repository, _ = fts_repository

    assert len(
        repository.search("permission", top_k=1)
    ) == 1


def test_rank_cd(fts_repository):

    repository, _ = fts_repository

    hits = repository.search(
        '"access permissions"',
        ranking="rank_cd",
    )

    assert [hit.document_id for hit in hits] == ["B"]


def test_generated_vector_updated(fts_repository):

    repository, connection = fts_repository

    with connection.cursor() as cursor:
        cursor.execute("""
            UPDATE fts_test_chunks
            SET content = 'CloudWatch monitors logs'
            WHERE chunk_id = 'A'
        """)

    assert repository.search("lambda") == []

    hits = repository.search("CloudWatch")

    assert [hit.document_id for hit in hits] == ["A"]


def test_parameterized_input(fts_repository):

    repository, connection = fts_repository

    repository.search("'; DROP TABLE chunks; --")

    with connection.cursor() as cursor:

        cursor.execute(
            "SELECT COUNT(*) FROM fts_test_chunks"
        )

        assert cursor.fetchone()[0] == 4