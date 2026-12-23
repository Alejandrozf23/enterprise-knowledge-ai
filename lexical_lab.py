from lexical_index import InvertedIndex, tokenize


CORPUS = {
    "D1": "Amazon S3 stores objects in buckets.",
    "D2": "IAM manages users roles and permissions.",
    "D3": "AWS Lambda executes code in response to events.",
    "D4": (
        "Lambda requires s3:PutObject permission "
        "to write objects to S3."
    ),
    "D5": (
        "AccessDenied occurs when IAM "
        "permissions are missing."
    ),
    "D6": (
        "PostgreSQL stores relational data "
        "and supports transactions."
    ),
    "D7": "Amazon Bedrock generates embeddings from text.",
    "D8": "S3 supports object encryption using AES256.",
    "D9": "HTTP 403 indicates forbidden access.",
    "D10": (
        "Conditional S3 writes use "
        "IfNoneMatch to prevent overwrites."
    ),
}


def ids(hits):
    return [hit.document_id for hit in hits]


def main():

    index = InvertedIndex(CORPUS)

    assert tokenize("IAM allows s3:PutObject.") == [
        "iam",
        "allows",
        "s3:putobject",
    ]

    # s3:PutObject is a single token.
    assert index.term_frequency("s3", "D4") == 1

    assert index.document_frequency("s3") == 4

    assert index.postings("s3") == {
        "D1", "D4", "D8", "D10"
    }

    assert index.document_frequency("unknown") == 0

    assert ids(index.search("s3:PutObject")) == [
        "D4"
    ]

    assert ids(index.search("HTTP 403")) == [
        "D9"
    ]

    assert ids(
        index.search(
            "lambda s3",
            match_all=True,
        )
    ) == ["D4"]

    assert ids(
        index.search("lambda unknown", match_all=True)
    ) == []

    assert index.search("") == []
    assert index.search("unknown") == []

    # Repeated query terms must not inflate scores.
    assert index.search("s3 s3") == index.search("s3")

    hits = index.search("lambda s3")

    assert hits[0].document_id == "D4"
    assert hits[0].score == 2

    # Postings must not expose mutable internal state.
    copied_postings = index.postings("s3")
    copied_postings.clear()

    assert index.document_frequency("s3") == 4

    # Invalid top_k.
    try:
        index.search("s3", top_k=True)
    except TypeError:
        pass
    else:
        raise AssertionError("Expected TypeError")

    try:
        index.search("s3", top_k=0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")

    print("Corpus size:", len(CORPUS))
    print("DF(s3):", index.document_frequency("s3"))
    print("TF(s3, D4):", index.term_frequency("s3", "D4"))

    for query in [
        "lambda s3",
        "s3:PutObject",
        "HTTP 403",
        "IAM permissions",
        "IfNoneMatch",
        "Como almacenar objetos en la nube",
    ]:
        print("\nQuery:", query)

        for hit in index.search(query):
            print(
                hit.document_id,
                hit.score,
                hit.content,
            )

    print("\nLEXICAL RETRIEVAL VALIDATION PASSED")


if __name__ == "__main__":
    main()