import json

from functools import partial
from getpass import getpass
from pathlib import Path
from statistics import mean

import psycopg

from eka.retrieval.lexical_index import InvertedIndex
from eka.retrieval.lexical_ranking import RankedLexicalIndex
from eka.infrastructure.postgres.postgres_lexical_repository import (
    PostgresLexicalRepository,
)
from eka.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    hit_at_k,
    reciprocal_rank_at_k,
    ndcg_at_k,
)


ROOT = Path(__file__).resolve().parents[1]
TOP_K = 5


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def summarize(rows):

    metrics = (
        "precision",
        "recall",
        "hit_rate",
        "mrr",
        "ndcg",
    )

    return {
        metric: mean(row[metric] for row in rows)
        for metric in metrics
    }


def evaluate_retriever(search, documents, queries):

    rows = []

    for item in queries:

        relevance = item["relevance"]

        if not set(relevance).issubset(documents):
            raise ValueError("unknown reference document")

        relevant = {
            doc_id
            for doc_id, grade in relevance.items()
            if grade > 0
        }

        hits = search(
            item["query"],
            top_k=TOP_K,
        )

        retrieved = [
            hit.document_id for hit in hits
        ]

        rows.append({
            "query_id": item["query_id"],
            "query": item["query"],
            "category": item["category"],
            "relevance": relevance,
            "retrieved": [
                {
                    "document_id": hit.document_id,
                    "score": float(hit.score),
                }
                for hit in hits
            ],
            "precision": precision_at_k(
                retrieved, relevant, TOP_K
            ),
            "recall": recall_at_k(
                retrieved, relevant, TOP_K
            ),
            "hit_rate": hit_at_k(
                retrieved, relevant, TOP_K
            ),
            "mrr": reciprocal_rank_at_k(
                retrieved, relevant, TOP_K
            ),
            "ndcg": ndcg_at_k(
                retrieved, relevance, TOP_K
            ),
        })

    categories = sorted({
        row["category"] for row in rows
    })

    return {
        "overall": summarize(rows),
        "by_category": {
            category: summarize([
                row for row in rows
                if row["category"] == category
            ])
            for category in categories
        },
        "results": rows,
    }


def prepare_fts_corpus(connection, documents):

    with connection.cursor() as cursor:

        cursor.execute("""
            CREATE TEMP TABLE lexical_benchmark (
                chunk_id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                search_vector TSVECTOR
                    GENERATED ALWAYS AS (
                        to_tsvector('english', content)
                    ) STORED
            ) ON COMMIT DROP
        """)

        cursor.executemany("""
            INSERT INTO lexical_benchmark
                (chunk_id, content)
            VALUES (%s, %s)
        """, list(documents.items()))

        cursor.execute("""
            CREATE INDEX lexical_benchmark_gin
            ON lexical_benchmark
            USING GIN (search_vector)
        """)

        cursor.execute(
            "ANALYZE lexical_benchmark"
        )


def main():

    documents = load_json(
        ROOT / "datasets/aws_retrieval_corpus.json"
    )["documents"]

    queries = load_json(
        ROOT / "datasets/aws_retrieval_queries.json"
    )["queries"]

    tf_index = InvertedIndex(documents)
    ranked_index = RankedLexicalIndex(documents)

    report = {
        "schema_version": 1,
        "document_count": len(documents),
        "query_count": len(queries),
        "top_k": TOP_K,
        "dataset": {
            "corpus": "aws_retrieval_corpus.json",
            "queries": "aws_retrieval_queries.json",
        },
        "retrievers": {},
    }

    password = getpass(
        "PostgreSQL eka_dev password: "
    )

    with psycopg.connect(
        host="127.0.0.1",
        port=5433,
        dbname="eka",
        user="eka_dev",
        password=password,
        connect_timeout=5,
    ) as connection:

        prepare_fts_corpus(
            connection,
            documents,
        )

        fts = PostgresLexicalRepository(
            connection,
            schema="pg_temp",
            table="lexical_benchmark",
        )

        configurations = {
            "tf": (
                tf_index.search,
                {
                    "tokenizer": "technical_v1",
                    "operator": "OR",
                },
            ),
            "tfidf": (
                ranked_index.search_tfidf,
                {
                    "idf": "smooth",
                    "operator": "OR",
                },
            ),
            "bm25": (
                partial(
                    ranked_index.search_bm25,
                    k1=1.2,
                    b=0.75,
                ),
                {"k1": 1.2, "b": 0.75},
            ),
            "bm25_k1_1_5": (
                partial(
                    ranked_index.search_bm25,
                    k1=1.5,
                    b=0.75,
                ),
                {"k1": 1.5, "b": 0.75},
            ),
            "postgres_fts_rank": (
                partial(
                    fts.search,
                    ranking="rank",
                ),
                {
                    "language": "english",
                    "query_parser": "websearch",
                    "ranking": "ts_rank",
                },
            ),
            "postgres_fts_rank_cd": (
                partial(
                    fts.search,
                    ranking="rank_cd",
                ),
                {
                    "language": "english",
                    "query_parser": "websearch",
                    "ranking": "ts_rank_cd",
                },
            ),
        }

        for name, (search, config) in (
            configurations.items()
        ):

            result = evaluate_retriever(
                search,
                documents,
                queries,
            )

            report["retrievers"][name] = {
                "configuration": config,
                **result,
            }

            print("\nRetriever:", name)

            for metric, value in (
                result["overall"].items()
            ):
                print(f"{metric}: {value:.6f}")

    output = ROOT / "reports/lexical_ranking.json"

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

    print(
        "\nLEXICAL RANKING BENCHMARK COMPLETED:",
        output,
    )


if __name__ == "__main__":
    main()