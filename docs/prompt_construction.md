# Prompt construction (P11.2)

`PromptBuilder` consumes an authorized `ContextBundle` from P11.1. It emits
immutable messages, application-side source provenance, template and request
SHA-256 digests, and complete serialized-message proxy accounting. It does not
perform access control, call models, or decide semantic answerability.
Empty context is rejected before generation; the caller should abstain locally.
Overflow is rejected; the caller must reduce evidence and rebuild. The builder
never truncates JSON. Only primary provenance is sent to the model; aliases
remain in the request. The digest identifies construction, not a provider call.

`validate_generated_answer` checks UTF-8 size (64 KiB default), strict JSON
keys/constants, status and citation membership, and returns an immutable value.
It does not verify factual support. Role separation and JSON serialization do
not prevent prompt injection. No history or tools are supported in this version.
The counter measures a neutral serialized representation, not actual provider
framing. A model-specific counter and provider-side budget validation are
required before real inference. Do not log raw prompts or sensitive provenance.

Offline replay (run from repository root):

```sh
python -m scripts.evaluate_prompt_construction --retrieval-report reports/advanced_retrieval_dev_bm25.json --output reports/prompt_construction_dev.json
python -m scripts.evaluate_prompt_construction --retrieval-report reports/advanced_retrieval_validation.json --output reports/prompt_construction.json
```

The benchmark uses the same versioned corpus and frozen rankings, rejects the
held-out test split, and reports construction latency, deterministic digests,
reference integrity and synthetic invalid-citation rejection. No generation
quality or provider latency is measured. Evidence budget 24 is an experimental
proxy from P11.1, not a production recommendation.
