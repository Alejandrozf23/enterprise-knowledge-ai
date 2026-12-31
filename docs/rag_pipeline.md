# Question-to-answer RAG orchestration

`eka.application.rag_service.RAGService` composes existing retrieval, optional
reranking, context assembly, versioned prompting, and validated generation.
The factory expects explicitly scoped retrievers; it is not an authorization
service. No new database schema or dependencies are required.

The service is synchronous and strict: dependency failures propagate as
`RAGExecutionError` with request-local telemetry; they never masquerade as
semantic abstentions. Empty retrieval or empty selected evidence skips the
provider. A model abstention retains usage. Citations resolve only against the
request provenance map, including equivalent sources retained by deduplication.

Generation timing includes the existing response validator. The generation
call count measures logical provider invocations, not HTTP requests or billing.
Known and potential token costs are separate; rates are experimental assumptions.
No retries or automatic fallback are introduced. Error causes may contain
sensitive data: do not emit chained tracebacks to public logs. Do not log raw
prompts or answers by default. The fixture report contains public sample answers.

## Reproduce

From the repository root with the package installed:

```sh
python -m scripts.evaluate_rag_pipeline --output reports/rag_pipeline_local.json
```

The offline report uses real BM25/RRF and scripted generation, not a neural
model. For real PostgreSQL FTS + exact pgvector with a local pinned embedding
model, activate the ML environment and use:

```sh
python -m scripts.evaluate_rag_pipeline --postgres --revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 --output reports/rag_pipeline_postgres.json
```

This persists a small public fixture in the development database. Optional
`--reranker-revision` enables the existing local Cross-Encoder. Add `--run
--profile eka-dev` and choose a fresh output path to explicitly enable paid
Nova Micro generation in us-east-1 (at most three Converse attempts, SDK
retries disabled, 4096 estimated input / 256 output token limits per call).
Estimated preflight is a byte proxy, not an exact tokenizer. The report checks
status and expected source membership, not factual entailment or robustness.
No live calls occur in CI. No production SLA, ACL, or groundedness certification
is claimed. The held-out retrieval dataset is not used to tune this smoke test.

## AWS authentication for local development

When running the live RAG pipeline with an AWS CLI login profile, the active Python environment must include AWS Common Runtime (CRT).

Install the CRT extra using the currently installed Botocore version:

```cmd
python -c "import botocore,subprocess,sys; subprocess.check_call([sys.executable,'-m','pip','install',f'botocore[crt]=={botocore.__version__}'])"
```

Validate dependency compatibility:

```cmd
python -m pip check
```

Verify AWS authentication without invoking a billable Bedrock model:

```cmd
python -c "import boto3; s=boto3.Session(profile_name='eka-dev',region_name='us-east-1'); s.client('sts').get_caller_identity(); print('AWS AUTHENTICATION PASSED')"
```

AWS CRT is required for the local login credential provider. It is not an unconditional dependency of the RAG application, offline tests, or Lambda ingestion artifact.

Live Bedrock evaluation requires explicit opt-in through `--run`. Successful authentication does not guarantee authorization to invoke a specific foundation model.

### End-to-End RAG Validation

Enterprise Knowledge AI has been successfully exercised against a live Amazon Bedrock foundation model using a complete retrieval-augmented generation pipeline.

The validated workflow combines:

- PostgreSQL full-text search and pgvector retrieval.
- Multilingual MiniLM embeddings.
- Reciprocal Rank Fusion.
- Budget-aware context assembly.
- Versioned prompt construction.
- Amazon Bedrock Converse API with Amazon Nova Micro.
- Strict response validation and citation resolution.
- Stage-level telemetry and token-based cost estimation.

#### Experimental Results

| Metric | Result |
|---|---:|
| Live validation scenarios passed | 3/3 |
| Expected response status match | 100% |
| Expected source match | 100% |
| Mean end-to-end latency | 588.41 ms |
| Median end-to-end latency | 388.87 ms |
| Total input tokens | 1,591 |
| Total output tokens | 66 |
| Estimated generation cost | $0.000064925 |
| Regression tests passed with FTS integration enabled | 787 |

The live evaluation includes direct knowledge retrieval, technical identifier retrieval, and model-driven abstention when the available evidence is insufficient.

Experimental report: [Live RAG evaluation](reports/rag_pipeline_live_v3.json).

#### Evaluation Boundaries

These results demonstrate functional integration on a small, curated public corpus. They do not establish production throughput, statistical reliability, comprehensive groundedness, enterprise authorization guarantees, or production service-level objectives.

Token preflight uses an estimated counting strategy for the evaluated model. Reported generation costs are calculated using explicit experimental pricing assumptions.

The Cross-Encoder reranking stage remains configurable, allowing controlled evaluation of retrieval quality, latency, and computational cost trade-offs.