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

## Experimental configuration selection

The default experimental retriever was selected
using the validation split before inspecting
test results.

Selected configuration:

- Retriever: dense_exact
- Embedding model: multilingual MiniLM-L12-v2
- Dimensions: 384
- Final top-k: 5
- Similarity: cosine

Validation results:

| Retriever | nDCG@5 | Recall@5 | p95 (ms) |
|---|---:|---:|---:|
| BM25 | 0.833333 | 0.833333 | 0.12 |
| PostgreSQL FTS | 0.333333 | 0.333333 | 12.11 |
| Dense Exact | 1.000000 | 1.000000 | 89.18 |
| Hybrid RRF | 1.000000 | 1.000000 | 117.62 |
| Cross-Encoder | 1.000000 | 1.000000 | 1599.51 |

BM25 and Dense Exact belong to the observed
Pareto frontier.

Dense Exact was selected because it achieved
the highest observed retrieval quality with
lower latency than the hybrid and reranking
configurations.

Hybrid retrieval and neural reranking remain
available for future adaptive retrieval
experiments.

The selection is experimental, not a
production deployment recommendation.

### Limitations

- Small synthetic evaluation dataset.
- Sparse relevance judgments.
- Only three answerable validation families.
- Sequential local CPU latency measurements.
- No calibrated answerability threshold.
- No production SLA or authorization assessment.
- No evidence of universal model equivalence.

## Final held-out test evaluation

The experimental retriever was selected using the validation split before inspecting the test results.

The held-out test split contains 10 queries, including 8 answerable queries and 2 unanswerable queries.

| Retriever | Recall@5 | MRR@5 | MAP@5 | nDCG@5 | p95 (ms) |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.750 | 0.750 | 0.750 | 0.750 | 10.23 |
| PostgreSQL FTS | 0.375 | 0.375 | 0.375 | 0.375 | 52.40 |
| Dense Exact | 1.000 | 1.000 | 1.000 | 1.000 | 314.72 |
| Hybrid RRF | 1.000 | 1.000 | 1.000 | 1.000 | 143.78 |
| Cross-Encoder | 1.000 | 1.000 | 1.000 | 1.000 | 2563.60 |

### Experimental decision

Dense Exact remains the selected experimental retriever.

Although Hybrid RRF belongs to the observed test Pareto frontier, the configuration selected during validation is retained to avoid test-driven model selection.

Dense Exact achieved perfect observed retrieval metrics on the eight answerable test queries.

Hybrid retrieval and Cross-Encoder reranking remain available for future experiments.

### Statistical comparison

- BM25 versus Dense Exact: 2 wins, 6 ties, 0 losses.
- PostgreSQL FTS versus Hybrid RRF: 5 wins, 3 ties, 0 losses.
- Dense Exact versus Hybrid RRF: 0 wins, 8 ties, 0 losses.
- Hybrid RRF versus Cross-Encoder: 0 wins, 8 ties, 0 losses.

Paired bootstrap evaluation used 10,000 resamples, seed 42, a 95% confidence level, and five answerable test families as sampling units.

Observed equality does not establish universal model equivalence.

### Answerability

Negative Cross-Encoder logits do not necessarily indicate irrelevant evidence.

Some answerable queries produced negative top logits, while unanswerable queries still retrieved semantically related documents.

No production answerability threshold was calibrated.

### Limitations

- Small synthetic corpus and limited query families.
- Sparse relevance judgments.
- Sequential local CPU measurements.
- No representative concurrency or production SLA assessment.
- No production ACL assessment.
- The reported p95 equals the observed maximum for this small test sample.
- The generated report records a dirty Git state; its original provenance metadata is preserved.
- Retrieval quality does not establish generated answer correctness or groundedness.

### Reproducibility

- Dataset: aws-retrieval-v2
- Evaluation split: test
- Source commit: ef53095
- Report: reports/advanced_retrieval_test.json
- Embedding model and reranker revisions are recorded in the report.

This evaluation establishes the experimental retrieval baseline for subsequent context engineering and retrieval-augmented generation modules.