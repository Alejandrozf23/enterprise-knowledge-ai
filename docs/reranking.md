# Cross-Encoder reranking

The retrieval stage uses PostgreSQL FTS and exact pgvector cosine search with
MiniLM embeddings. Reciprocal rank fusion combines scoped candidates. A local
BGE Cross-Encoder scores query/document pairs jointly, retaining the entire
FusedHit and its provenance. It does not generate embeddings or new candidates.
Negative logits are valid; scores are not calibrated probabilities.

## Contracts

- `RerankerProvider.score` returns one finite numeric score per input document,
  in the same order. The immutable model ID identifies model, revision and
  scoring configuration.
- `LocalRerankerProvider` uses CPU, a pinned model revision and cached files;
  token overflow is rejected rather than silently truncated. Raw logits are
  requested through Identity activation.
- `RerankingRetriever` validates candidate identity, output cardinality and model
  identity; sorts by descending logit and preserves RRF order on ties.
- Strict mode propagates failures; no fallback or authorization system is
  implemented by this layer. Scope must be applied upstream before inference.

## Reproduce the evaluation

Use the existing PostgreSQL schema through migration 016 and the existing
`.venv-embeddings` environment. From the repository root on Windows CMD:

```bat
docker compose up -d --wait
.venv-embeddings\Scripts\activate
python -m scripts.evaluate_reranking --revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 --reranker-revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e
```

The script requests the eka_app password without echoing it. It uses the
existing public AWS corpus and queries, reuses the P10.3 fixture and records
SHA-256 digests of both dataset files. No AWS requests are made. It indexes the
fixture using the existing repositories and warms up the models before timing.
The report is `reports/reranking.json`. Use `--overwrite` only to intentionally
replace an existing report.

At each candidate depth (5, 10, 20), RRF and Cross-Encoder receive exactly the
same candidate list, with final top-k=5. Depths 5 and 10 share retrieval with 10
candidates requested per source; depth 20 requests 20 per source. Actual pool
sizes may be smaller. The report includes candidate recall, five retrieval
metrics, per-query provenance, pair counts and p50/p95 timings by stage.

Timings are single-query sequential measurements after warm-up, not concurrent
load tests. Shared retrieval time is attributed to both variants; total is
retrieval plus reranking time, excluding model loading/indexing and application
network overhead. Twelve queries are insufficient to establish generalization.
The larger candidate pool can improve recall but reranking cannot recover
missing candidates. No quality improvement or production SLA is assumed.

## Tests

Ordinary CI uses synthetic scores and a fake neural model; it does not install
or download PyTorch or neural weights for these tests. The opt-in PostgreSQL
integration verifies that out-of-scope chunks are never passed to the scorer.
The real local benchmark validates the installed neural model separately.
