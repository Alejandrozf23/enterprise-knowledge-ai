import json

from pathlib import Path
from statistics import mean

from eka.retrieval.lexical_index import InvertedIndex
from eka.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    hit_at_k,
    reciprocal_rank_at_k,
    ndcg_at_k,
)


ROOT = Path(__file__).resolve().parents[1]


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def summarize(results):

    metrics = (
        "precision",
        "recall",
        "hit_rate",
        "reciprocal_rank",
        "ndcg",
    )

    return {
        metric: mean(
            row[metric] for row in results
        )
        for metric in metrics
    }


def evaluate(documents, queries, *, k=5):

    index = InvertedIndex(documents)
    results = []

    for item in queries:

        relevance = item["relevance"]

        if not set(relevance).issubset(documents):
            raise ValueError("unknown relevance document")

        relevant = {
            document_id
            for document_id, grade in relevance.items()
            if grade > 0
        }

        hits = index.search(
            item["query"],
            top_k=k,
        )

        retrieved = [
            hit.document_id
            for hit in hits
        ]

        results.append({
            "query_id": item["query_id"],
            "query": item["query"],
            "category": item["category"],
            "relevance": relevance,
            "retrieved": [
                {
                    "document_id": hit.document_id,
                    "score": hit.score,
                }
                for hit in hits
            ],
            "precision": precision_at_k(
                retrieved, relevant, k
            ),
            "recall": recall_at_k(
                retrieved, relevant, k
            ),
            "hit_rate": hit_at_k(
                retrieved, relevant, k
            ),
            "reciprocal_rank": reciprocal_rank_at_k(
                retrieved, relevant, k
            ),
            "ndcg": ndcg_at_k(
                retrieved, relevance, k
            ),
        })

    categories = sorted({
        row["category"] for row in results
    })

    return {
        "schema_version": 1,
        "retriever": "lexical_tf_v1",
        "top_k": k,
        "document_count": len(documents),
        "query_count": len(queries),
        "overall": summarize(results),
        "by_category": {
            category: summarize([
                row for row in results
                if row["category"] == category
            ])
            for category in categories
        },
        "results": results,
    }


def main():

    corpus = load_json(
        ROOT / "datasets/aws_retrieval_corpus.json"
    )

    queries = load_json(
        ROOT / "datasets/aws_retrieval_queries.json"
    )

    report = evaluate(
        corpus["documents"],
        queries["queries"],
        k=5,
    )

    output = ROOT / "reports/lexical_retrieval.json"
    output.parent.mkdir(exist_ok=True)

    output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("Documents:", report["document_count"])
    print("Queries:", report["query_count"])

    print(json.dumps(
        report["overall"],
        indent=2,
    ))

    print(json.dumps(
        report["by_category"],
        indent=2,
    ))

    print("LEXICAL EVALUATION COMPLETED:", output)


if __name__ == "__main__":
    main()