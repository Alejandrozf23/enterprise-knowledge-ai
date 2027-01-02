# Enterprise Knowledge AI (EKA)

**A Python engineering project for enterprise document intelligence, hybrid information retrieval and retrieval-augmented generation (RAG).**

[![Python tests](https://github.com/Alejandrozf23/enterprise-knowledge-ai/actions/workflows/python-tests.yml/badge.svg)](https://github.com/Alejandrozf23/enterprise-knowledge-ai/actions/workflows/python-tests.yml)
[![PostgreSQL integration](https://github.com/Alejandrozf23/enterprise-knowledge-ai/actions/workflows/database-tests.yml/badge.svg)](https://github.com/Alejandrozf23/enterprise-knowledge-ai/actions/workflows/database-tests.yml)
[![ANN benchmark](https://github.com/Alejandrozf23/enterprise-knowledge-ai/actions/workflows/ann-tests.yml/badge.svg)](https://github.com/Alejandrozf23/enterprise-knowledge-ai/actions/workflows/ann-tests.yml)

EKA addresses a common enterprise knowledge problem: how to turn documents into searchable, traceable evidence and ultimately generate answers with attributable sources, while controlling latency, inference cost and failure recovery. It is a personal engineering portfolio, not an existing production service or a representation of an employer's systems.

**Current scope:** AWS ingestion MVP validated in a personal development account; relational and vector persistence, hybrid retrieval, reranking and evaluation validated locally and in CI. The synchronous RAG service integrates versioned context/prompt construction with Amazon Bedrock generation. A curated live PostgreSQL + Bedrock smoke passed; it does not establish answer quality or production readiness. Offline generative evaluation now separates claim support, contradiction, citation quality and abstention, using annotated fixtures and an optional revision-pinned NLI adapter. Production authorization, independent generative quality validation and cloud deployment of the full RAG service remain future work.

## Architecture

```mermaid
flowchart LR
  subgraph Cloud["AWS ingestion MVP"]
    S3["S3 incoming JSON / JSONL"] --> L["Lambda: validate, normalize, chunk"]
    L --> A["S3 immutable artifacts"]
    L --> CW["CloudWatch"]
  end
  subgraph Local["Local indexing and retrieval"]
    A -. "artifact handoff" .-> P["Document-to-vector pipeline"]
    P --> C["Persistent embedding cache"]
    C --> E["MiniLM / Titan embeddings"]
    E --> PG["PostgreSQL + pgvector"]
    P --> PG
    Q["Question"] --> R["Lexical + dense retrieval"]
    PG --> R
    R --> F["Reciprocal Rank Fusion"]
    F --> X["Optional Cross-Encoder"]
    F --> CT["Context assembly"]
    X --> CT
    CT --> B["Versioned PromptBuilder"]
    B --> G["LLMProvider / Converse"]
    G --> V["Strict JSON + citation validation"]
  end
  V --> Z["RAG result: answer, sources, usage, trace"]
  Z -. "captured evidence + annotated claims" .-> FV["Offline generative evaluation / NLI"]
```

The diagram describes component relationships, not a deployed end-to-end service. The AWS-to-local artifact handoff is not an automated distributed workflow. The RAG application service also composes these components into a single query flow. See [RAG orchestration](docs/rag_pipeline.md) for reproducible smoke commands and limitations.

## Engineering highlights

| Capability | Implementation and evidence |
| --- | --- |
| Serverless ingestion | S3 events, Lambda, SAM, immutable content-addressed artifacts, CloudWatch; historical cloud smoke tests |
| Transactional indexing | PostgreSQL repositories, document/chunk relationships, model-specific embeddings, audit lineage and replay recovery |
| Cost-aware embeddings | Local multilingual MiniLM and real Titan V2 experiments; persistent cache with leases and fencing tokens |
| Retrieval | Exact cosine search, TF-IDF, BM25, PostgreSQL FTS/GIN, hybrid RRF; experimental HNSW and IVFFlat benchmarks |
| Neural reranking | Version-pinned BGE Cross-Encoder, paired ranking evaluation and latency trade-offs |
| Evaluation | Recall, MRR, MAP, graded nDCG, family-aware splits, paired bootstrap, Pareto analysis and illustrative regression gates |
| Context and prompting | Budgeted evidence selection, exact deduplication with provenance, versioned prompts and request digests |
| Generation | Provider abstraction, Nova Micro Converse adapter, explicit exact or estimated token preflight, strict answer contract, bounded attempts and estimated token cost |
| RAG orchestration | Strict dependency-injected query service, early abstention, citation resolution, stage timing and usage accounting; offline smoke and opt-in database/live runners |
| Generative evaluation | Offline atomic-claim NLI, citation validity/correctness/completeness, abstention and selective risk; explicit quality gates and annotated fixtures |
| Software quality | Installable `src` package, unit and integration tests, Python 3.12/3.13 CI, wheel smoke checks |

## Experimental results

The end-to-end RAG integration reached 787 passing tests with local FTS enabled (20 skipped), before the generative evaluation increment. CI also runs separate PostgreSQL and ANN integration workflows; live status is shown by the badges above.

Results below are historical local measurements on curated technical fixtures, not production SLAs or claims of generalization. The held-out retrieval fixture contains 10 questions (8 answerable); ranking metrics exclude unanswerable questions. Latencies are sequential p95 measurements on a development machine, not concurrent load tests.

| Retriever | Recall@5 | MRR@5 | nDCG@5 | p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| BM25 | .750 | .750 | .750 | 10.2 |
| PostgreSQL FTS | .375 | .375 | .375 | 52.4 |
| Dense exact | 1.000 | 1.000 | 1.000 | 314.7 |
| Hybrid RRF | 1.000 | 1.000 | 1.000 | 143.8 |
| Cross-Encoder | 1.000 | 1.000 | 1.000 | 2563.6 |

Source: [held-out retrieval report](reports/advanced_retrieval_test.json). The small fixture does not establish that hybrid retrieval is always faster than dense search. The reranker added latency without improving these held-out ranking metrics; it remains optional. Exact search remains the baseline because approximate-index recall did not meet the illustrative quality target in the synthetic ANN experiment.

Additional evidence: [ANN benchmark](reports/ann_benchmark.json), [embedding cache concurrency](reports/embedding_cache.json), [hybrid retrieval](reports/hybrid_retrieval.json), [reranking](reports/reranking.json), [context assembly](reports/context_assembly.json), [prompt construction](reports/prompt_construction.json), [simulated generation smoke](reports/llm_generation.json). The generation smoke is scripted and cannot establish groundedness, answer correctness or resistance to prompt injection.

### Generative evaluation evidence

The [live RAG smoke](reports/rag_pipeline_live_v3.json) validates the curated query flow, not factual support. The [local NLI lab](reports/nli_lab_baseline.json) achieved 14/15 correct three-class predictions and binary support F1 of 1.00 on fifteen development pairs; one neutral example was misclassified as contradiction. Batch 4 reduced total measured inference time from 2.21 s to 1.65 s. These small, single-run results are not calibrated or representative of production. The [fixture-oracle report](reports/generative_evaluation_simulated.json) verifies metric plumbing only. See [generative evaluation](docs/generative_evaluation.md) for reproduction and limitations.

## Quick start (no AWS calls)

Prerequisites: Python 3.12 or 3.13, Git; Docker Compose for database exercises only. From the repository root (Windows CMD):

```cmd
git clone https://github.com/Alejandrozf23/enterprise-knowledge-ai.git
cd enterprise-knowledge-ai
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-dev.txt -r requirements-db.txt
python -m pip install -e . --no-deps
python scripts/check_package_install.py
python -m pytest -q
python -m scripts.evaluate_llm_generation
python -m scripts.evaluate_generative --output reports/generative_evaluation_smoke.json
```

On Linux/macOS, activate with `source .venv/bin/activate`. The normal test suite skips integration cases that require explicit configuration; CI provisions disposable PostgreSQL and executes those separately. The generation smoke does not need model weights, a database or AWS credentials.

For PostgreSQL, copy `.env.example` to `.env`, choose a local-only password and run `docker compose up -d --wait`. On a fresh database, apply the schema migrations `001`, `005`, `006`, `011`, `013`, `015` in order (see [database CI workflow](.github/workflows/database-tests.yml) for exact commands). Set the application role password interactively. Do not apply schema migrations blindly to an existing database. See [document pipeline](docs/document_pipeline.md) and [lexical ranking](docs/lexical_ranking.md) for examples. The neural benchmarks require separate optional dependencies and cached, revision-pinned models as described in their docs.

## Repository layout

```text
src/eka/
  application/       Document-to-vector and RAG orchestration
  documents/         Domain models, identity, ingestion and chunking
  persistence/       Repository contracts
  embeddings/        Embedding interfaces, cache, vector operations
  retrieval/         Lexical and hybrid retrieval
  reranking/         Neural ranking interfaces
  context/           Evidence assembly and token budgeting
  prompting/         Prompt construction and answer contract
  generation/        LLM abstraction, results, errors and pricing
  infrastructure/    AWS, PostgreSQL and local ML adapters
  evaluation/        Retrieval and generative evaluation, quality gates
scripts/             Reproducible experiment entry points
sql/                 Schema and integrity checks
tests/               Unit and integration tests
datasets/            Versioned public/synthetic technical fixtures
reports/             Experimental evidence
docs/                Design and reproduction guides
```

## Design decisions and boundaries

- Separate expensive model calls from database transactions; replay and cache reuse reduce duplicate work, but do not guarantee exactly-once external inference.
- Preserve model identity and dimensions. Never compare vectors from incompatible embedding spaces.
- Keep ranking quality distinct from ANN recall and generation quality; measure each stage separately.
- Apply explicit budget limits and distinguish reported usage from potentially billable failed requests. No global cost guarantee across processes.
- Treat retrieved content as untrusted. Structural validation and citation membership are not factual verification or authorization. Tenant ACL/RLS enforcement, adversarial evaluation and production-grade monitoring remain future work.
- Keep PostgreSQL local for development; RDS, OpenSearch, Redis and additional managed infrastructure are not required by this implementation.

## Documentation and next steps

[Package architecture](docs/package_architecture.md) · [Embedding cache](docs/embedding_cache.md) · [Hybrid retrieval](docs/hybrid_retrieval.md) · [Advanced evaluation](docs/advanced_retrieval_evaluation.md) · [Context engineering](docs/context_engineering.md) · [Prompt construction](docs/prompt_construction.md) · [LLM generation](docs/llm_generation.md)

Next milestones: independent generative evaluation, automated claim extraction, access controls, API delivery and deployment hardening. The refactored SAM artifact can be built locally; the previously validated cloud ingestion stack is not evidence that the newer generation or database components have been deployed.
