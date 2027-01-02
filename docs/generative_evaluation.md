# Offline generative evaluation

EKA separates structural response validation from evidence support. The existing RAG service is unchanged. `GenerativeEvaluator` accepts annotated atomic claims and the exact evidence supplied to generation; `EntailmentProvider` abstracts pairwise NLI. `LocalNLIProvider` loads its cached model lazily, on CPU in FP32, with an immutable revision, explicit batch size and no silent truncation. The base package and ordinary CI do not require model weights or AWS.

## Reproduce

From the installed repository root:

```cmd
python -m scripts.evaluate_generative --output reports/generative_evaluation_smoke.json
```

The default fixture oracle tests the evaluation machinery against annotated labels. It is not an independent judge. To evaluate with a cached model in the optional ML environment:

```cmd
python -m scripts.evaluate_generative --local --revision 8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c --batch-size 4 --output reports/generative_evaluation_local.json
```

Install optional dependencies as described in the repository, including SentencePiece. If the model is absent, download the pinned checkpoint explicitly before running. Output files must not already exist. No AWS calls or database are necessary. The reported first-call time includes lazy model loading; it is not warmed inference latency. The historical [NLI lab baseline](../reports/nli_lab_baseline.json) records the separate user-run experiment (14/15 multiclass, 6 TP, 9 TN, no FP/FN; batch 4: 1648 ms versus batch 1: 2205 ms). N13 was wrongly classified as contradiction instead of neutral. These fifteen examples are development fixtures, not an independent holdout.

## Definitions and policy

- Faithfulness: supported claims / all annotated claims. Contradiction and neutral rates use the same denominator. Conflicting source verdicts conservatively resolve to contradiction; inspect individual source predictions. This independent-source approach cannot prove claims requiring joint evidence or establish which policy is current.
- Citation validity: existing references / all claim-source references. Citation correctness: references individually supporting the claim / all references (including missing IDs). Completeness: claims with at least one supporting citation / all claims. A claim with conflicting evidence can still have an individually supporting citation; contradiction is reported independently.
- Coverage: answered / all queries. Correct abstention: abstained unanswerable / unanswerable. False abstention: abstained answerable / answerable. Selective risk: incorrect answered / answered, using independent answer correctness annotations, not NLI scores. Technical errors are not semantic abstentions.
- Undefined denominators are null. `generative_gate` rejects missing or undefined required metrics. The example NLI thresholds are illustrative and do not certify production readiness. The synthetic answers intentionally contain failures; do not interpret their aggregate scores as actual RAG quality.

## Connect to the existing service

In an authorized offline experiment, a wrapper around the existing LLM provider can retain the exact `PromptRequest` in memory. After `RAGService.answer`, pass that request and result to `evidence_from_request`. It checks matching digests and provenance, returns all supplied evidence (not just cited evidence), and never retrieves a new context. Supply independently annotated claims and their source IDs to `GenerativeEvaluator.evaluate`. EKA does not yet extract atomic claims automatically or persist a production audit snapshot. Do not retain private prompt text or source content in ordinary logs. Request digest equality is a correlation check, not cryptographic authentication of an untrusted snapshot.

## Limitations and next steps

The NLI model is an experimental offline evaluator, not an authorization boundary or a guarantee of factual truth. Scores are not calibrated. Expand independent human-reviewed hard negatives, assess claim extraction and multi-source entailment, measure false positives by critical slice, and compare candidate judges on unseen families before deploying a runtime verification gate. Keep the held-out retrieval benchmark unchanged.

## Local NLI Experimental Results

The production NLI adapter was evaluated using `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` at revision `8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c`, running on CPU with FP32 precision, a batch size of 4, and a maximum sequence length of 512 tokens.

| Metric | Result |
|---|---:|
| NLI development pairs | 15 |
| Multiclass accuracy | 93.33% |
| Binary support precision | 100% |
| Binary support recall | 100% |
| Binary support F1 | 1.00 |
| Observed binary false positive rate | 0.00 |
| First-call latency, including model loading | 12,930 ms |

The adapter reproduced the historical laboratory classification results, including the technical identifier error in case N13.

### Multi-source aggregation limitation

In scenario G03, the model correctly identified supporting evidence in S1 but incorrectly classified the unrelated source S2 as contradictory. The conservative contradiction-first aggregation policy consequently classified the entire claim as contradicted.

This reduced measured faithfulness from 66.67% with the deterministic oracle to 50.00% with the local NLI provider.

The aggregation policy remains unchanged to avoid overfitting the development fixtures.

### Operational decision

The NLI provider is retained as an experimental offline evaluation component. It is not enabled as an autonomous production answer-approval mechanism.

The datasets contain curated development examples and manually annotated claims. These results do not establish live RAG answer quality, calibrated model confidence, statistical generalization, or production readiness.

See `reports/generative_evaluation_local.json` for the complete experimental results.
