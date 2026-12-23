import json
import math

from pathlib import Path
from statistics import mean

from lexical_index import InvertedIndex
from lexical_ranking import (
    RankedLexicalIndex,
    smooth_idf,
    bm25_idf,
)
from retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    hit_at_k,
    reciprocal_rank_at_k,
    ndcg_at_k,
)


def ids(hits):
    return [hit.document_id for hit in hits]


def validate():

    assert math.isclose(
        smooth_idf(20, 20),
        1.0,
    )

    assert smooth_idf(20, 1) > smooth_idf(20, 10)

    assert math.isclose(
        bm25_idf(20, 10),
        math.log(2),
    )

    index = RankedLexicalIndex({
        "A": "lambda lambda lambda " + "noise " * 100,
        "B": "lambda lambda",
        "C": "s3:PutObject permission",
    })

    assert ids(
        index.search_tfidf("lambda")
    )[0] == "A"

    assert ids(
        index.search_bm25("lambda", b=0)
    )[0] == "A"

    assert ids(
        index.search_bm25("lambda", b=1)
    )[0] == "B"

    assert ids(
        index.search_bm25("s3:PutObject")
    ) == ["C"]

    assert index.search_bm25("unknown") == []
    assert index.search_tfidf("") == []

    assert (
        index.search_bm25("lambda lambda")
        == index.search_bm25("lambda")
    )

    assert RankedLexicalIndex({}).search_bm25("x") == []

    assert RankedLexicalIndex({
        "empty": "..."
    }).search_bm25("x") == []

    for kwargs in (
        {"top_k": True},
        {"top_k": 0},
        {"k1": 0},
        {"k1": float("nan")},
        {"k1": True},
        {"b": 1.5},
        {"b": True},
    ):
        try:
            index.search_bm25("lambda", **kwargs)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(
                f"Invalid parameters accepted: {kwargs}"
            )

    print("RANKING VALIDATION PASSED")


def benchmark():

    corpus = json.loads(
        Path(
            "datasets/aws_retrieval_corpus.json"
        ).read_text(encoding="utf-8")
    )["documents"]

    queries = json.loads(
        Path(
            "datasets/aws_retrieval_queries.json"
        ).read_text(encoding="utf-8")
    )["queries"]

    tf_index = InvertedIndex(corpus)
    ranked_index = RankedLexicalIndex(corpus)

    retrievers = {
        "TF": tf_index.search,
        "TF-IDF": ranked_index.search_tfidf,
        "BM25": ranked_index.search_bm25,
    }

    for name, search in retrievers.items():

        rows = []

        for item in queries:

            relevance = item["relevance"]

            relevant = {
                doc_id
                for doc_id, grade in relevance.items()
                if grade > 0
            }

            retrieved = ids(
                search(item["query"], top_k=5)
            )

            rows.append({
                "precision": precision_at_k(
                    retrieved, relevant, 5
                ),
                "recall": recall_at_k(
                    retrieved, relevant, 5
                ),
                "hit_rate": hit_at_k(
                    retrieved, relevant, 5
                ),
                "mrr": reciprocal_rank_at_k(
                    retrieved, relevant, 5
                ),
                "ndcg": ndcg_at_k(
                    retrieved, relevance, 5
                ),
            })

        print("\nRetriever:", name)

        for metric in rows[0]:
            value = mean(
                row[metric] for row in rows
            )
            print(f"{metric}: {value:.6f}")


if __name__ == "__main__":
    validate()
    benchmark()