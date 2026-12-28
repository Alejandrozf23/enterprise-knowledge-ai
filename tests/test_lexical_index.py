import pytest

from eka.retrieval.lexical_index import InvertedIndex, tokenize


@pytest.fixture
def index():
    return InvertedIndex({
        "D1": "S3 stores objects",
        "D2": "IAM permissions",
        "D3": "Lambda uses S3 S3",
        "D4": "s3:PutObject permission",
    })


@pytest.mark.parametrize(
    "text,expected",
    [
        ("AWS Lambda.", ["aws", "lambda"]),
        ("s3:PutObject", ["s3:putobject"]),
        ("HTTP 403", ["http", "403"]),
        ("Straße", ["strasse"]),
        ("", []),
        ("...", []),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected


@pytest.mark.parametrize("value", [None, 123, True])
def test_invalid_text(value):
    with pytest.raises(TypeError):
        tokenize(value)


def test_term_frequency(index):
    assert index.term_frequency("S3", "D3") == 2


def test_document_frequency(index):
    assert index.document_frequency("S3") == 2


def test_missing_frequency(index):
    assert index.term_frequency("unknown", "D1") == 0
    assert index.document_frequency("unknown") == 0


def test_identifier_is_preserved(index):
    hits = index.search("s3:PutObject")
    assert [hit.document_id for hit in hits] == ["D4"]


def test_rank_by_frequency(index):
    hits = index.search("S3")
    assert [hit.document_id for hit in hits] == ["D3", "D1"]
    assert [hit.score for hit in hits] == [2, 1]


def test_boolean_and(index):
    hits = index.search("lambda s3", match_all=True)
    assert [hit.document_id for hit in hits] == ["D3"]


def test_boolean_or(index):
    hits = index.search("iam s3")
    assert [hit.document_id for hit in hits] == [
        "D3", "D1", "D2"
    ]


def test_unknown_and_term(index):
    assert index.search("s3 missing", match_all=True) == []


def test_unknown_or_term(index):
    assert index.search("s3 missing") == index.search("s3")


@pytest.mark.parametrize("query", ["", "...", "unknown"])
def test_empty_results(index, query):
    assert index.search(query) == []


def test_top_k(index):
    assert len(index.search("s3", top_k=1)) == 1


def test_repeated_query_terms(index):
    assert index.search("s3 s3") == index.search("s3")


def test_postings_copy(index):
    postings = index.postings("s3")
    postings.clear()

    assert index.postings("s3") == {"D1", "D3"}


def test_deterministic_tie_break():
    index = InvertedIndex({
        "B": "aws",
        "A": "aws",
    })

    assert [
        hit.document_id for hit in index.search("aws")
    ] == ["A", "B"]


def test_original_content_preserved(index):
    assert index.search("s3:PutObject")[0].content == (
        "s3:PutObject permission"
    )


@pytest.mark.parametrize("value", [True, 1.5, "2", None])
def test_invalid_top_k_type(index, value):
    with pytest.raises(TypeError):
        index.search("s3", top_k=value)


@pytest.mark.parametrize("value", [0, -1])
def test_invalid_top_k_value(index, value):
    with pytest.raises(ValueError):
        index.search("s3", top_k=value)


def test_invalid_match_all(index):
    with pytest.raises(TypeError):
        index.search("s3", match_all=1)


def test_invalid_document_id():
    with pytest.raises(TypeError):
        InvertedIndex({1: "AWS"})


def test_empty_document_id():
    with pytest.raises(ValueError):
        InvertedIndex({" ": "AWS"})


def test_empty_corpus():
    assert InvertedIndex({}).search("aws") == []