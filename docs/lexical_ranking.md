# Advanced Lexical Retrieval

## Overview

Enterprise Knowledge AI implements multiple lexical retrieval strategies to evaluate the effect of term weighting, frequency saturation, document length normalization and linguistic preprocessing on information retrieval quality.

## Implemented retrievers

- Term Frequency (TF).
- Additive TF-IDF with smoothed inverse document frequency.
- BM25 with configurable k1 and b parameters.
- PostgreSQL Full-Text Search using ts_rank.
- PostgreSQL Full-Text Search using ts_rank_cd.

## BM25 configuration

The default configuration is k1=1.2 and b=0.75. An additional configuration using k1=1.5 is included in the comparative benchmark.

Technical identifier-aware tokenization and inverted index candidate generation are reused from the foundational lexical retrieval implementation.

## PostgreSQL architecture

Document chunks include a stored generated tsvector column derived from their original content using the English text search configuration.

A GIN index supports persistent lexical candidate retrieval.

The PostgreSQL lexical repository uses parameterized queries, dependency injection, configurable ranking functions and deterministic tie-breaking.

Native PostgreSQL text ranking is not equivalent to BM25.

## Evaluation

The benchmark uses the existing educational AWS corpus containing 20 documents and 12 labeled queries.

Run:

`python -m scripts.evaluate_lexical_ranking`

The resulting report is stored in `reports/lexical_ranking.json`.

Evaluation metrics include Precision@5, Recall@5, Hit Rate@5, MRR@5 and nDCG@5.

## Experimental limitations

The corpus is small and synthetic. Benchmark results are intended for learning and regression testing, not production performance certification.

Python retrievers use OR-based candidate generation, whereas PostgreSQL websearch queries generally use implicit AND between unquoted terms.

Consequently, differences in retrieval quality may result from tokenization, candidate selection or ranking.

PostgreSQL linguistic normalization may split technical identifiers. Exact identifier validation and hybrid lexical-dense retrieval will be addressed separately.

## Next steps

- Dense and sparse retrieval comparison.
- Reciprocal Rank Fusion.
- Technical identifier filtering.
- Hybrid retrieval.
- Cross-encoder reranking.
- Retrieval evaluation using larger domain-specific datasets.
-
## Benchmark results

Evaluation dataset: 20 documents, 12 labeled queries, Top-K=5.

| Retriever | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| TF | 0.200000 | 0.791667 | 0.791667 | 0.783173 |
| TF-IDF | 0.200000 | 0.791667 | 0.791667 | 0.783173 |
| BM25 (k1=1.2) | 0.200000 | 0.791667 | 0.791667 | 0.784840 |
| BM25 (k1=1.5) | 0.200000 | 0.791667 | 0.791667 | 0.784840 |
| PostgreSQL ts_rank | 0.133333 | 0.555556 | 0.583333 | 0.559468 |
| PostgreSQL ts_rank_cd | 0.133333 | 0.555556 | 0.583333 | 0.559468 |

### Findings

- Both BM25 configurations achieved identical aggregate evaluation metrics.
- BM25 slightly improved nDCG over TF and TF-IDF.
- All evaluated strategies achieved full recall on technical identifier queries.
- PostgreSQL FTS achieved zero recall on the semantic and multilingual query categories under the current configuration.
- Python lexical retrievers also demonstrated limitations on semantic and multilingual queries.
- Differences in candidate generation, linguistic preprocessing and ranking prevent attributing the observed results exclusively to ranking algorithms.

### Architectural implications

These results motivate hybrid retrieval using complementary lexical and neural embedding-based retrievers.

Reciprocal Rank Fusion will be evaluated against the existing lexical baselines using the same corpus and relevance judgments.

The benchmark is an educational regression dataset rather than a statistically representative production evaluation.

Full experimental results are available in [lexical_ranking.json](../reports/lexical_ranking.json).
