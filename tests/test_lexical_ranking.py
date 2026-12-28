import math

import pytest

from eka.retrieval.lexical_ranking import (
    RankedLexicalIndex,
    smooth_idf,
    bm25_idf,
)


@pytest.fixture
def index():
    return RankedLexicalIndex({
        "A": "lambda lambda lambda " + "noise " * 100,
        "B": "lambda lambda",
        "C": "s3:PutObject permission",
    })


def ids(hits):
    return [hit.document_id for hit in hits]


@pytest.mark.parametrize("idf", [smooth_idf, bm25_idf])
def test_rare_term_has_higher_weight(idf):
    assert idf(20, 1) > idf(20, 10)


@pytest.mark.parametrize("idf", [smooth_idf, bm25_idf])
def test_zero_document_frequency(idf):
    assert math.isfinite(idf(20, 0))


def test_smooth_idf_formula():
    assert smooth_idf(20, 20) == 1.0


def test_bm25_idf_formula():
    assert bm25_idf(20, 10) == pytest.approx(
        math.log(2)
    )


@pytest.mark.parametrize("idf", [smooth_idf, bm25_idf])
@pytest.mark.parametrize("n,df", [
    (-1, 0),
    (10, -1),
    (10, 11),
])
def test_invalid_counts(idf, n, df):
    with pytest.raises(ValueError):
        idf(n, df)


@pytest.mark.parametrize("idf", [smooth_idf, bm25_idf])
@pytest.mark.parametrize("n,df", [
    (True, 1),
    (10, False),
    (10.0, 1),
])
def test_invalid_count_types(idf, n, df):
    with pytest.raises(TypeError):
        idf(n, df)


def test_tfidf_ranking(index):
    assert ids(index.search_tfidf("lambda")) == [
        "A", "B"
    ]


def test_bm25_without_length_normalization(index):
    assert ids(
        index.search_bm25("lambda", b=0)
    ) == ["A", "B"]


def test_bm25_with_length_normalization(index):
    assert ids(
        index.search_bm25("lambda", b=1)
    ) == ["B", "A"]


def test_bm25_default_configuration(index):
    assert index.search_bm25("lambda") == (
        index.search_bm25(
            "lambda",
            k1=1.2,
            b=0.75,
        )
    )


def test_bm25_known_score():

    index = RankedLexicalIndex({
        "A": "lambda",
        "B": "noise",
    })

    hit = index.search_bm25("lambda")[0]

    assert hit.score == pytest.approx(
        math.log(2)
    )


def test_bm25_saturation():

    index = RankedLexicalIndex({
        "A": "lambda " * 100,
        "B": "noise",
    })

    hit = index.search_bm25(
        "lambda",
        b=0,
    )[0]

    expected = bm25_idf(2, 1) * (
        100 * 2.2 / 101.2
    )

    assert hit.score == pytest.approx(expected)


@pytest.mark.parametrize("method", [
    "search_tfidf",
    "search_bm25",
])
def test_exact_identifier(index, method):
    search = getattr(index, method)
    assert ids(search("s3:PutObject")) == ["C"]


@pytest.mark.parametrize("method", [
    "search_tfidf",
    "search_bm25",
])
@pytest.mark.parametrize("query", ["", "...", "unknown"])
def test_empty_results(index, method, query):
    assert getattr(index, method)(query) == []


@pytest.mark.parametrize("method", [
    "search_tfidf",
    "search_bm25",
])
def test_empty_corpus(method):
    index = RankedLexicalIndex({})
    assert getattr(index, method)("lambda") == []


def test_all_documents_without_tokens():
    index = RankedLexicalIndex({"A": "..."})
    assert index.search_bm25("lambda") == []


@pytest.mark.parametrize("method", [
    "search_tfidf",
    "search_bm25",
])
def test_duplicate_query_terms(index, method):
    search = getattr(index, method)

    assert search("lambda lambda") == search("lambda")


@pytest.mark.parametrize("method", [
    "search_tfidf",
    "search_bm25",
])
def test_deterministic_tie_break(method):

    index = RankedLexicalIndex({
        "B": "lambda",
        "A": "lambda",
    })

    assert ids(
        getattr(index, method)("lambda")
    ) == ["A", "B"]


@pytest.mark.parametrize("method", [
    "search_tfidf",
    "search_bm25",
])
def test_top_k(index, method):
    assert len(
        getattr(index, method)("lambda", top_k=1)
    ) == 1


@pytest.mark.parametrize("method", [
    "search_tfidf",
    "search_bm25",
])
@pytest.mark.parametrize("value", [True, 1.5, None])
def test_invalid_top_k_type(index, method, value):
    with pytest.raises(TypeError):
        getattr(index, method)(
            "lambda", top_k=value
        )


@pytest.mark.parametrize("method", [
    "search_tfidf",
    "search_bm25",
])
@pytest.mark.parametrize("value", [0, -1])
def test_invalid_top_k_value(index, method, value):
    with pytest.raises(ValueError):
        getattr(index, method)(
            "lambda", top_k=value
        )


@pytest.mark.parametrize("value", [
    0, -1, float("nan"), float("inf")
])
def test_invalid_k1(index, value):
    with pytest.raises(ValueError):
        index.search_bm25("lambda", k1=value)


@pytest.mark.parametrize("value", [
    -0.1, 1.1, float("nan"), float("inf")
])
def test_invalid_b(index, value):
    with pytest.raises(ValueError):
        index.search_bm25("lambda", b=value)


@pytest.mark.parametrize("kwargs", [
    {"k1": True},
    {"b": False},
    {"k1": "1.2"},
])
def test_invalid_parameter_type(index, kwargs):
    with pytest.raises(TypeError):
        index.search_bm25("lambda", **kwargs)


def test_validate_parameters_on_empty_corpus():
    index = RankedLexicalIndex({})

    with pytest.raises(ValueError):
        index.search_bm25("lambda", k1=0)


def test_original_content_preserved(index):
    assert index.search_bm25(
        "s3:PutObject"
    )[0].content == "s3:PutObject permission"