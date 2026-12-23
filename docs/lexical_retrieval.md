# Lexical Retrieval and Information Retrieval Evaluation

## Architecture

The lexical retrieval engine implements an in-memory inverted index using Python dictionaries, sets and term-frequency counters.

The tokenizer applies Unicode case folding and preserves technical identifiers such as `s3:PutObject` as individual searchable terms.

## Capabilities

- Inverted index construction.
- Term and document frequency statistics.
- Boolean AND and OR retrieval.
- Term-frequency ranking.
- Deterministic tie-breaking.
- Preservation of original document content.
- Defensive input validation.
- Precision, Recall, Hit Rate, MRR and nDCG evaluation.

## Evaluation

The project includes a versioned educational AWS corpus containing 20 documents and 12 manually labeled queries across four categories:

- Technical identifiers.
- Lexical retrieval.
- Semantic retrieval.
- Multilingual retrieval.

Run the evaluation from the repository root:

`python -m scripts.evaluate_lexical_retrieval`

The resulting report is stored in `reports/lexical_retrieval.json`.

## Limitations

Term-frequency ranking does not account for document length, frequency saturation or inverse document frequency. It does not provide semantic understanding, phrase matching or automatic multilingual retrieval.

The corpus is synthetic and intended for reproducible learning and regression testing rather than production quality certification.

## Next steps

The same evaluation corpus will support comparisons with TF-IDF, BM25, dense retrieval, hybrid search and reranking.