# Advanced retrieval evaluation

P10.5 adds a standard-library evaluation core and a locally curated AWS technical fixture. The original P10.1–P10.4 datasets and reports are unchanged. The new fixture has 32 short documents and 30 queries (12 dev, 8 validation, 10 test), including four unanswerable questions and explicit hard negatives. Families are split together. The old queries are all dev. The new questions are authored examples, not independent production queries or expert-certified labels; sparse qrels treat unjudged documents as zero for ranking metrics. A future independently annotated dataset is needed for deployment decisions.

Ranking metrics use k=5, grades >=2 for binary relevance, AP divided by the total relevant count, and exponential graded nDCG. Unanswerable questions are excluded from ranking metrics, not silently scored zero. The optional logit threshold yields separate answerability metrics; a score is not a calibrated probability. Freeze any threshold on validation before evaluating test. Reported quality gates are illustrative and not security gates. Authorization is outside this public fixture.

The live benchmark reuses the existing PostgreSQL fixture and adapters, with a separate p105 document identity prefix, scoped exact dense search, FTS, RRF (depth 10 per retriever, k=60), and Cross-Encoder on the same fused pool. The in-memory BM25 baseline uses the same corpus. Local models must already be cached. No Bedrock or AWS API calls are made. Timing is one warmed sequential measurement per query; paired hybrid and reranker measurements share retrieval latency. Reported p95 is nearest-rank, not a production SLA. The bootstrap resamples whole families with replacement, pooling queries in selected families; small samples and family counts limit inference. Pareto maximizes nDCG and minimizes measured p95 only. Reports contain per-query rankings, explicit negatives, missing positives, judged coverage, split, dataset digests and git state. Do not compare latency across machines without controlling hardware and runtime configuration.

From the repository root (Windows CMD):

```cmd
python -m pytest tests/test_advanced_evaluation.py -q
python -m scripts.evaluate_advanced_retrieval --split dev --output reports/advanced_retrieval_dev_bm25.json
docker compose up -d --wait
.venv-embeddings\Scripts\activate
python -m pip install -e . --no-deps
python -m scripts.evaluate_advanced_retrieval --split validation --live --revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 --reranker-revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e --output reports/advanced_retrieval_validation.json
```

Inspect validation results before selecting a fixed configuration. Use a fresh report name for each run. The optional `--threshold` is a fixed experimental logit decision rule, not a calibrated model. The test split should not be used to tune the configuration. Store the experimental reports after reviewing them for sensitive data. The script writes fixture documents and vectors to the local database; it does not delete existing records or provision resources.
