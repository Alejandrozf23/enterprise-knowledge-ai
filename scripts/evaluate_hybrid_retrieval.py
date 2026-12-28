import argparse
import hashlib
import json
import math
from dataclasses import asdict
from getpass import getpass
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from eka.retrieval.hybrid_retriever import HybridRetriever
from eka.retrieval.rank_fusion import validate_fusion_config
from eka.retrieval.retrieval_adapters import DenseRetrieverAdapter, LexicalRetrieverAdapter
from eka.evaluation.retrieval_metrics import (
    hit_at_k, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank_at_k,
)
from eka.retrieval.retrieval_models import ChunkMetadata, FusedHit, validate_limit

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("precision", "recall", "hit_rate", "mrr", "ndcg")


def build_benchmark_fixture(documents, *, prefix="p103"):
    """Use the real ingestion artifact builder and a one-chunk-per-label corpus.

    No silent whitespace or chunking changes: the fixture must contain exactly
    the text used by the earlier lexical benchmark.
    """
    from eka.infrastructure.aws.document_persistence import build_persisted_batch

    if not isinstance(documents, dict) or not documents:
        raise ValueError("documents must be a nonempty dictionary")
    if not isinstance(prefix, str) or not prefix.strip() or prefix != prefix.strip().lower():
        raise ValueError("fixture prefix must be normalized lowercase text")
    rows = []
    titles = set()
    for label, text in documents.items():
        if not isinstance(label, str) or not label.strip() or label != label.strip():
            raise ValueError("invalid dataset label")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("invalid dataset content")
        if text != " ".join(text.split()) or len(text.split()) > 100:
            raise ValueError(f"{label}: fixture requires one chunk with unchanged content")
        title = f"{prefix} {label.lower()}"
        if title in titles:
            raise ValueError("dataset labels collide after title normalization")
        titles.add(title)
        rows.append({"title": title, "content": text, "word_count": len(text.split())})
    artifact = build_persisted_batch(
        "local-benchmark", "incoming/p103.json",
        {"documents": rows, "stats": {"total": len(rows), "unique": len(rows), "duplicates": 0}},
    )
    catalog, labels = {}, {}
    for (label, text), doc in zip(documents.items(), artifact["documents"], strict=True):
        if len(doc["chunks"]) != 1 or doc["chunks"][0]["content"] != text:
            raise ValueError("fixture changed corpus content or chunk count")
        chunk = doc["chunks"][0]
        cid = chunk["chunk_id"]
        if cid in catalog:
            raise ValueError("duplicate fixture chunk identity")
        catalog[cid] = ChunkMetadata(cid, doc["document_id"], text)
        labels[cid] = label
    return artifact, catalog, labels


def validate_queries(queries, documents):
    if not isinstance(queries, list) or not queries:
        raise ValueError("queries must be a nonempty list")
    seen = set()
    for row in queries:
        if not isinstance(row, dict):
            raise ValueError("invalid query row")
        for field in ("query_id", "query", "category"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"invalid {field}")
        if row["query_id"] in seen:
            raise ValueError("duplicate query identity")
        seen.add(row["query_id"])
        relevance = row.get("relevance")
        if not isinstance(relevance, dict) or not set(relevance).issubset(documents):
            raise ValueError("unknown or invalid reference document")
        if any(type(g) is not int or not 0 <= g <= 3 for g in relevance.values()):
            raise ValueError("relevance grades must be integers from 0 to 3")


def summarize(rows):
    if not rows:
        raise ValueError("cannot summarize an empty evaluation")
    times = sorted(row["latency_ms"] for row in rows)
    return {
        **{metric: mean(row[metric] for row in rows) for metric in METRICS},
        "latency_p50_ms": median(times),
        "latency_p95_ms": times[math.ceil(.95 * len(times)) - 1],
    }


def evaluate_search(search, labels, queries, *, top_k=5):
    """Evaluate against original dataset labels, never against hashed IDs."""
    validate_limit(top_k)
    rows = []
    for item in queries:
        relevance = item["relevance"]
        relevant = {label for label, grade in relevance.items() if grade > 0}
        start = perf_counter()
        hits = search(item["query"], top_k=top_k)
        elapsed = (perf_counter() - start) * 1000
        if len(hits) > top_k:
            raise ValueError("retriever exceeded final result limit")
        retrieved = [labels[hit.chunk_id] for hit in hits]
        details = []
        for label, hit in zip(retrieved, hits, strict=True):
            record = {
                "label": label, "chunk_id": hit.chunk_id,
                "document_id": hit.document_id, "score": hit.score,
            }
            if isinstance(hit, FusedHit):
                record["contributions"] = [asdict(c) for c in hit.contributions]
            else:
                record["retriever"] = hit.retriever
            details.append(record)
        rows.append({
            "query_id": item["query_id"], "query": item["query"],
            "category": item["category"], "relevance": relevance,
            "retrieved": details,
            "precision": precision_at_k(retrieved, relevant, top_k),
            "recall": recall_at_k(retrieved, relevant, top_k),
            "hit_rate": hit_at_k(retrieved, relevant, top_k),
            "mrr": reciprocal_rank_at_k(retrieved, relevant, top_k),
            "ndcg": ndcg_at_k(retrieved, relevance, top_k),
            "latency_ms": elapsed,
        })
    return {
        "overall": summarize(rows),
        "by_category": {
            category: summarize([row for row in rows if row["category"] == category])
            for category in sorted({row["category"] for row in rows})
        },
        "results": rows,
    }


def build_experiments(bm25, fts, dense, *, candidate_k=10, k=60):
    """Return independent baseline and fusion configurations in fixed order."""
    def hybrid(lexical, name, weights):
        retrievers = {name: lexical, "dense": dense}
        engine = HybridRetriever(retrievers, candidate_k=candidate_k, k=k, weights=weights)
        return engine.search, {
            "candidate_k": candidate_k, "rrf_k": k,
            "weights": weights, "mode": "strict", "execution": "sequential",
        }

    return {
        "bm25": (bm25.search, {"k1": 1.2, "b": .75}),
        "postgres_fts_rank": (fts.search, {"configuration": "english", "ranking": "ts_rank"}),
        "dense_exact": (dense.search, {"distance": "cosine", "search": "exact"}),
        "bm25_dense_rrf": hybrid(bm25, "bm25", {"bm25": 1., "dense": 1.}),
        "fts_dense_rrf": hybrid(fts, "fts", {"fts": 1., "dense": 1.}),
        "bm25_dense_weighted_70_30": hybrid(bm25, "bm25", {"bm25": .7, "dense": .3}),
        "bm25_dense_weighted_30_70": hybrid(bm25, "bm25", {"bm25": .3, "dense": .7}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/hybrid_retrieval.json")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing report")
    args = parser.parse_args()
    try:
        validate_limit(args.candidate_k)
        validate_limit(args.top_k)
        validate_fusion_config(["bm25", "dense"], k=args.rrf_k, weights=None, top_k=args.top_k)
        if args.candidate_k < args.top_k:
            raise ValueError("benchmark candidate-k must be at least top-k")
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    if args.output.exists() and not args.overwrite:
        parser.error("report exists; use --overwrite or select another output path")

    corpus_path = ROOT / "datasets/aws_retrieval_corpus.json"
    queries_path = ROOT / "datasets/aws_retrieval_queries.json"
    corpus_bytes, queries_bytes = corpus_path.read_bytes(), queries_path.read_bytes()
    documents = json.loads(corpus_bytes.decode("utf-8"))["documents"]
    queries = json.loads(queries_bytes.decode("utf-8"))["queries"]
    artifact, catalog, labels = build_benchmark_fixture(documents)
    validate_queries(queries, documents)

    from eka.infrastructure.postgres.database_config import connect_database
    from eka.embeddings.document_embedding import embed_artifact
    from eka.embeddings.embedding_repository import ModelSpec
    from eka.infrastructure.ml.local_embedding_provider import LocalEmbeddingProvider
    from eka.infrastructure.postgres.postgres_document_repository import PostgresDocumentRepository
    from eka.infrastructure.postgres.postgres_embedding_repository import PostgresEmbeddingRepository
    from eka.infrastructure.postgres.postgres_lexical_repository import PostgresLexicalRepository

    password = getpass("PostgreSQL eka_app password: ")

    def connect():
        return connect_database(password=password)

    with connect() as conn:
        role, database = conn.execute("SELECT current_user, current_database()").fetchone()
        if role != "eka_app":
            raise RuntimeError("run this benchmark with the eka_app application role")
        extension = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
        if extension is None:
            raise RuntimeError("pgvector extension missing")
        extension = extension[0]

    provider = LocalEmbeddingProvider(revision=args.revision, local_files_only=True)
    model = ModelSpec(provider.model_id, "local", provider.dimensions, True)
    for item in queries:
        if provider.token_count(item["query"]) > provider.max_seq_length:
            raise ValueError(f"query exceeds model token limit: {item['query_id']}")

    # Index once, outside all query-latency measurements. Reuse real repositories.
    start = perf_counter()
    records = embed_artifact(artifact, provider, batch_size=8)
    if {rec.chunk_id for rec in records} != set(catalog) or len(records) != len(catalog):
        raise RuntimeError("incomplete or duplicate fixture embeddings")
    PostgresDocumentRepository(connect).save_artifact(artifact)
    vector_repo = PostgresEmbeddingRepository(connect)
    vector_repo.save(model, records)
    index_ms = (perf_counter() - start) * 1000

    # Verify persisted coverage for precisely this fixture and model.
    with connect() as conn:
        count = conn.execute("""SELECT count(*) FROM public.embeddings
            WHERE model_id=%s AND dimensions=%s AND chunk_id=ANY(%s::text[])""",
            (model.model_id, model.dimensions, list(catalog))).fetchone()[0]
    if count != len(catalog):
        raise RuntimeError("persisted fixture coverage mismatch")

    bm25 = LexicalRetrieverAdapter.from_bm25(catalog)
    dense = DenseRetrieverAdapter(provider, vector_repo, model, catalog)
    report = {
        "schema_version": 1,
        "document_count": len(documents), "chunk_count": len(catalog),
        "query_count": len(queries), "top_k": args.top_k,
        "candidate_k": args.candidate_k, "rrf_k": args.rrf_k,
        "dataset": {
            "corpus": corpus_path.name, "queries": queries_path.name,
            "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
            "queries_sha256": hashlib.sha256(queries_bytes).hexdigest(),
            "fixture": "one chunk per original label, unchanged text",
        },
        "model_id": model.model_id, "model_revision": args.revision,
        "dimensions": model.dimensions, "pgvector_extension": extension,
        "database_role": role, "database_name": database,
        "indexed_embeddings": count, "indexing_ms": index_ms,
        "tie_break": "chunk_id ascending; P10.2 used original labels",
        "timing": "Sequential single-query wall time; includes query embedding and DB access. "
                  "Indexing/model loading excluded; fixed experiment order, no load test.",
        "scope": "explicit fixture chunk IDs in both SQL retrieval paths; not an authorization system",
        "retrievers": {},
    }
    # Keep the FTS connection in autocommit read mode: no idle transaction
    # remains open while local query inference runs in another component.
    with connect() as lexical_connection:
        lexical_connection.autocommit = True
        fts = LexicalRetrieverAdapter.from_postgres_fts(
            PostgresLexicalRepository(lexical_connection), catalog
        )
        experiments = build_experiments(bm25, fts, dense,
                                        candidate_k=args.candidate_k, k=args.rrf_k)
        for name, (search, config) in experiments.items():
            result = evaluate_search(search, labels, queries, top_k=args.top_k)
            report["retrievers"][name] = {"configuration": config, **result}
            metrics = result["overall"]
            print(f"{name}: recall={metrics['recall']:.6f} mrr={metrics['mrr']:.6f} "
                  f"ndcg={metrics['ndcg']:.6f} p95={metrics['latency_p95_ms']:.3f} ms")

    body = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w" if args.overwrite else "x", encoding="utf-8") as file:
        file.write(body)
    print(f"HYBRID RETRIEVAL BENCHMARK COMPLETED: {args.output}")


if __name__ == "__main__":
    main()
