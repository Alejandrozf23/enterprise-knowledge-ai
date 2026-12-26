# Hybrid retrieval and Reciprocal Rank Fusion

## Purpose

P10.3 combines lexical and neural retrieval without comparing incompatible raw scores. The implementation extends the existing PostgreSQL/pgvector and BM25/FTS components; it does not introduce a new database, cloud service, or model dependency.

## Architecture

```text
Query -> scoped BM25 or PostgreSQL FTS ----\
       -> query embedding + exact pgvector --+-> RRF -> chunk-level top-k
```

`RetrievalHit` distinguishes a stable chunk ID from its parent document ID. `FusedHit` retains original scores, one-based ranks, weights and RRF contributions for every contributing retriever. The engine uses the rank-only `reciprocal_rank_fusion` function and deterministic score-descending, chunk-ID-ascending ordering. Conflicting metadata and duplicate identities inside a ranking are rejected. Two chunks from one document remain distinct candidates.

`LexicalRetrieverAdapter` wraps the current BM25 implementation or FTS repository. The legacy FTS `RankedSearchHit.document_id` is interpreted as the indexed chunk ID and resolved against an explicit catalog. The new optional `chunk_ids` parameter restricts the SQL candidate set before ranking and LIMIT; the default unscoped API remains unchanged. `DenseRetrieverAdapter` checks the provider/model identity and dimension, generates one query vector, and uses the existing exact vector repository with the same candidate scope.

The benchmark catalog is an explicit allowlist of fixture chunk IDs. It isolates evaluation from other database records; it is **not** a tenant authorization implementation. In a real multi-tenant service, build the catalog from trusted, authorized metadata and enforce corresponding restrictions in each data access path. Do not accept arbitrary client-provided IDs as proof of access.

## Fusion and limits

For candidate `d`, RRF is `sum(weight / (k + rank))` over the rankings containing `d`. Ranks start at one. An absent candidate contributes zero. Zero-weight retrievers are not called by `HybridRetriever`. Weights need not sum to one; equal weights of 1/1 and 0.5/0.5 yield the same ordering (different score magnitudes). RRF scores are not probabilities. Raw lexical and cosine scores remain available only as provenance.

Default experiment settings: candidate depth 10 per retriever, final top-k 5, RRF constant 60. Both retrieval depths are bounded by the existing pgvector search limit of 100. Direct hybrid searches can return more than one retriever's candidate depth, bounded by the union. Strict mode propagates errors rather than silently degrading. Retrieval is sequential; no concurrency or circuit breaker is introduced in this increment.

## Reproduce the benchmark locally

Prerequisites: existing P10.2 database schema, `eka_app` application role, cached MiniLM model revision, and the existing `.venv-embeddings` with database and SDK dependencies. Start the existing Docker Compose service if it is stopped. Do not reapply migrations or create cloud resources.

Windows CMD, from the repository root:

```bat
.venv-embeddings\Scripts\activate
python -m scripts.evaluate_hybrid_retrieval --revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42
deactivate
```

The script reads the existing `datasets/aws_retrieval_corpus.json` and `datasets/aws_retrieval_queries.json`. It builds a deterministic, one-chunk-per-label fixture with the actual ingestion artifact builder; the exact corpus text must survive chunking. It embeds the fixture with the pinned local model, saves it through the existing repositories, verifies persisted coverage, and scopes both SQL searches to those IDs. Fixture rows remain in the local development database. Re-running the script requires `--overwrite` or a different `--output`; it does not delete or overwrite conflicting vector identities. If a persistence conflict occurs, inspect the existing vector/model identity rather than suppressing the error.

The seven experiments use the same corpus, queries, graded relevance judgments and final top-k:

- BM25 (k1=1.2, b=0.75).
- PostgreSQL FTS (English configuration, ts_rank).
- Exact pgvector cosine retrieval with local MiniLM.
- BM25 + dense RRF, equal weights.
- FTS + dense RRF, equal weights.
- BM25 + dense weighted RRF, lexical/dense 70/30.
- BM25 + dense weighted RRF, lexical/dense 30/70.

The generated `reports/hybrid_retrieval.json` contains per-query ranked labels, hashed chunk and document IDs, contribution details, overall and per-category Precision@K, Recall@K, Hit Rate@K, MRR@K, nDCG@K, and measured p50/p95 retrieval latency in milliseconds. Precision uses the same denominator K as P10.1/P10.2. The report records the dataset digests and pinned model identity. The real benchmark uses chunk IDs for deterministic ties, whereas the older lexical report used dataset labels; small tie-driven differences are possible. Compare the seven configurations within this report rather than claiming improvements solely against historic numbers.

Query latency includes the local embedding call (where applicable), adapter and repository work, and fusion; model loading and fixture indexing are excluded. The experiment runs configurations in a fixed order with one measurement per query; warm caches and small sample size affect timing. This is an educational retrieval benchmark, not a production load test or a held-out generalization estimate. Do not assume hybrid wins. Exact identifier coverage and multilingual queries are evaluated by category; dedicated identifier routing, reranking, advanced query transformations, access control and LLM generation remain future work.

## Testing

```bat
python -m pytest tests/test_rank_fusion.py tests/test_hybrid_retriever.py tests/test_hybrid_benchmark.py -q
python -m pytest -q
```

Unit tests do not require a database server, real model weights, or AWS. `tests/test_hybrid_integration.py` uses the existing explicit `EKA_FTS_TEST_DSN` opt-in and an isolated synthetic fixture. It verifies real scoped FTS, real pgvector, both hybrid combinations, parent identity, provenance, and exclusion of out-of-scope rows. It leaves its fixture in the selected development/test database; CI uses a disposable service. The existing database workflow runs this test with `eka_app`. The Python matrix and ANN benchmark workflow need no new changes.

## Known boundaries

The current exact vector path is intentionally retained as a quality baseline. No ANN tuning, production ACLs, distributed rate limiting, fallback mode, cache integration for query embeddings, or hosted deployment is implemented in P10.3. No Bedrock calls are made by the benchmark. The repository does not yet generate RAG answers; this module produces ranked evidence for subsequent reranking and generation stages.
