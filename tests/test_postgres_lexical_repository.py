from unittest.mock import MagicMock

import pytest

from eka.infrastructure.postgres.postgres_lexical_repository import (
    PostgresLexicalRepository,
)


@pytest.fixture
def repository():

    connection = MagicMock()

    cursor = (
        connection.cursor.return_value
        .__enter__.return_value
    )

    cursor.fetchall.return_value = [
        ("chunk-1", "AWS Lambda", 0.25)
    ]

    return (
        PostgresLexicalRepository(connection),
        connection,
        cursor,
    )


def test_search_result(repository):

    repo, _, _ = repository

    result = repo.search("lambda")

    assert len(result) == 1
    assert result[0].document_id == "chunk-1"
    assert result[0].content == "AWS Lambda"
    assert result[0].score == 0.25


def test_parameterized_query(repository):

    repo, _, cursor = repository

    query = "'; DROP TABLE chunks; --"

    repo.search(query, top_k=3)

    statement, parameters = (
        cursor.execute.call_args.args
    )

    assert parameters == (query, 3)
    assert query not in statement.as_string()


@pytest.mark.parametrize("ranking,function", [
    ("rank", "pg_catalog.ts_rank("),
    ("rank_cd", "pg_catalog.ts_rank_cd("),
])
def test_ranking_selection(
    repository, ranking, function
):
    repo, _, cursor = repository

    repo.search("lambda", ranking=ranking)

    statement = cursor.execute.call_args.args[0]

    assert function in statement.as_string()


def test_no_internal_commit(repository):

    repo, connection, _ = repository

    repo.search("lambda")

    connection.commit.assert_not_called()


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query(repository, query):

    repo, _, cursor = repository

    assert repo.search(query) == []
    cursor.execute.assert_not_called()


def test_no_results(repository):

    repo, _, cursor = repository

    cursor.fetchall.return_value = []

    assert repo.search("unknown") == []


@pytest.mark.parametrize("value", [
    True, None, 1.5
])
def test_invalid_top_k_type(repository, value):

    repo, _, _ = repository

    with pytest.raises(TypeError):
        repo.search("lambda", top_k=value)


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_top_k_value(repository, value):

    repo, _, _ = repository

    with pytest.raises(ValueError):
        repo.search("lambda", top_k=value)


def test_invalid_ranking(repository):

    repo, _, _ = repository

    with pytest.raises(ValueError):
        repo.search("lambda", ranking="bm25")


@pytest.mark.parametrize("query", [None, 123, True])
def test_invalid_query(repository, query):

    repo, _, _ = repository

    with pytest.raises(TypeError):
        repo.search(query)