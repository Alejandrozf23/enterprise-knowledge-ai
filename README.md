# Enterprise Knowledge AI

**Ingeniería Python para procesamiento documental y base técnica de una plataforma de conocimiento con GenAI.**

`enterprise-knowledge-ai` es un proyecto de portafolio orientado a construir, de forma incremental y verificable, un pipeline de ingesta, validación, normalización, deduplicación y fragmentación de documentos. La ingesta serverless en AWS, persistencia vectorial local y recuperación híbrida con reranking ya se han validado en hitos previos. La generación RAG todavía está pendiente.

> **Baseline P10.4:** commit `f5544b0`, 618 pruebas aprobadas y 20 omitidas con FTS habilitado; tres workflows exitosos. La refactorización modular conserva este comportamiento como criterio de aceptación.

## Prompt Construction (P11.2)

Provider-neutral prompts, strict response contracts and offline evaluation. See [Prompt Construction](docs/prompt_construction.md).

## Context Engineering (P11.1)

Ensamblado determinista de evidencia, presupuesto y trazabilidad, sin invocar un LLM. Consulte [Context Engineering](docs/context_engineering.md) para contratos, limitaciones y evaluacion offline.

## Contenido

- [Estado y alcance](#estado-y-alcance)
- [Arquitectura](#arquitectura)
- [Funcionalidades implementadas](#funcionalidades-implementadas)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Ejecución y pruebas locales](#ejecución-y-pruebas-locales)
- [Integración con AWS](#integración-con-aws)
- [Seguridad y control de costes](#seguridad-y-control-de-costes)
- [Limitaciones conocidas](#limitaciones-conocidas)
- [Hoja de ruta](#hoja-de-ruta)
- [Criterios de verificación del MVP](#criterios-de-verificación-del-mvp)

## Estado y alcance

| Área | Estado | Evidencia disponible |
| --- | --- | --- |
| Normalización, validación y modelos documentales | **Implementado** | Tests automatizados locales |
| Deduplicación y estadísticas de colecciones | **Implementado** | Tests automatizados locales |
| Lectura JSON/JSONL y procesamiento incremental | **Implementado** | Tests automatizados locales |
| Fragmentación de documentos (*chunking*) | **Implementado** | Tests automatizados locales |
| Adaptador de eventos S3 y punto de entrada Lambda | **Implementado localmente** | Pruebas con clientes simulados |
| Integración continua en GitHub Actions | **Configurada y verificada** | Matriz Python 3.12 / 3.13 |
| Empaquetado y validación de AWS SAM | **Validado localmente** | `sam validate --lint` y `sam build` |
| Autenticación AWS y controles IAM | **Configurados en el laboratorio** | IAM, MFA y AWS CLI/STS |
| Bucket S3 para artefactos de despliegue | **Creado y verificado** | Región, bloqueo público y cifrado |
| Presupuesto y alertas AWS | **Configurados** | Presupuesto y destinatario verificados |
| Stack de ingesta S3 → Lambda → CloudWatch | **Validado en AWS (P7.7)** | Ingesta, CloudWatch y persistencia inmutable |
| Embeddings, vector store, retrieval, RAG y agentes | **Parcialmente implementado** | Embeddings, pgvector y recuperación; generación RAG y agentes pendientes |

**Calidad confirmada:** último resultado local observado: **618 tests aprobados en P10.4** (`pytest`). El workflow `.github/workflows/python-tests.yml` se ha ejecutado satisfactoriamente con Python 3.12 y 3.13. No se afirma un porcentaje de cobertura, un despliegue productivo ni una certificación profesional basándose en estas pruebas.

## Arquitectura

### 1. Pipeline Python implementado

```mermaid
flowchart LR
    A[Documentos JSON / JSONL] --> B[Lectura e ingesta]
    B --> C[Validación y normalización]
    C --> D[Deduplicación y estadísticas]
    D --> E[Modelos documentales]
    E --> F[Chunking por palabras]
    F --> G[Fragmentos y metadatos]
```

El pipeline privilegia funciones con contratos claros, comprobaciones defensivas, manejo explícito de excepciones, no mutación de entradas cuando corresponde y pruebas automatizadas.

### 2. Arquitectura serverless validada en AWS (P7.7)

```mermaid
flowchart LR
    U[Archivo sintético .json / .jsonl] --> S3[(Bucket S3 de entrada)]
    S3 -->|ObjectCreated + filtros| L[AWS Lambda Python 3.12]
    L --> P[Pipeline de ingesta Python]
    L --> CW[CloudWatch Logs 7 días]
```

La arquitectura está declarada en `template.yaml` y se validó en AWS en P7.7. La versión modular requiere una nueva validación local y, antes de un futuro despliegue, revisión del change set.

El bucket de **artefactos SAM**, creado por separado, almacena paquetes para un futuro despliegue y **no recibe documentos del pipeline de negocio**.

## Funcionalidades implementadas

### Normalización y validación

- `src/eka/documents/document_normalizer.py`: `normalize_document()` y `normalize_documents()`. Valida datos de entrada y normaliza títulos, contenido y conteos de palabras sin modificar los originales.
- `src/eka/documents/document_batch_validator.py`: `validate_document_batch()` y la excepción de dominio `DocumentBatchError`. Aplica políticas de validación de lotes y puede rechazar duplicados.
- `src/eka/documents/document_models.py`: `NormalizedDocument` y `build_document_records()`. Modelo mediante `dataclass`, invariantes, inmutabilidad de campos y serialización con `to_dict()`.

### Colecciones y estadísticas

- `src/eka/documents/document_collection_processor.py`: `process_document_collection()` y `process_document_collection_with_stats()`.
- Deduplicación basada en **título y contenido normalizados**, preservando la primera aparición y el orden.
- Estadísticas `total`, `unique` y `duplicates`, sujetas al invariante `total = unique + duplicates`.

### Ingesta y fragmentación

- `src/eka/documents/document_ingestion.py`: `load_document_batch()`, `iter_jsonl_objects()` y `load_jsonl_batch()`. Lectura de JSON/JSONL, validación de formatos, iteración incremental de líneas y reutilización del pipeline.
- `src/eka/documents/document_chunking.py`: `chunk_document()` y `build_chunks()`. Estrategias `fixed` y `single`, tamaños configurables, solapamiento y metadatos de fragmentación.
- **Alcance actual del chunking:** segmentación por palabras mediante `split()`; **no** utiliza todavía tokenizadores específicos de LLM.

### Adaptador de AWS S3 y Lambda

- `src/eka/infrastructure/aws/s3_ingestion.py`: `extract_s3_objects()`, `load_s3_batch()` y `process_s3_event()`.
- Interpreta registros de eventos S3, decodifica claves de objetos y filtra el prefijo `incoming/` con extensiones `.json` y `.jsonl`.
- Utiliza un cliente S3 inyectable; las pruebas sustituyen AWS por clientes simulados.
- Limita las lecturas a **5 MiB por objeto**, cierra los cuerpos de respuesta y utiliza archivos temporales sin convertir claves S3 en rutas locales.
- `src/eka/infrastructure/aws/lambda_handler.py`: `lambda_handler(event, context)` crea el cliente de `boto3` en ejecución, delega la ingesta y registra información de procesamiento.

**Consideración operacional:** S3 puede entregar notificaciones más de una vez. El adaptador contempla el procesamiento de múltiples registros y la propagación de errores, pero dispone de persistencia inmutable condicional desde P7.7; no tiene una cola de reintentos/DLQ implementada ni garantías exactly-once.

## Estructura del repositorio

```text
enterprise-knowledge-ai/
  src/eka/
    documents/
    embeddings/
    retrieval/
    reranking/
    application/
    persistence/
    infrastructure/
      aws/
      postgres/
      ml/
    evaluation/
  tests/
  scripts/
  datasets/
  sql/
  docs/
  reports/
  labs/ (local, ignored)
  .github/workflows/
  pyproject.toml
  compose.yaml
  template.yaml
  requirements*.txt
  README.md
```

Los directorios `build/lambda/` y `.aws-sam/` se generan localmente y se mantienen excluidos del control de versiones.

## Ejecución y pruebas locales

### Requisitos

- Python compatible con el proyecto (runtime AWS preparado: **Python 3.12**; CI comprobada también con **Python 3.13**).
- `pip` y un entorno virtual recomendado.
- Dependencias declaradas en `requirements.txt` y `requirements-dev.txt`.
- AWS CLI v2 y AWS SAM CLI **solo** para tareas relacionadas con la infraestructura AWS.

### Instalación en Windows (Command Prompt)

Desde la raíz del repositorio:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-db.txt
python -m pip install -e . --no-deps
```

### Ejecutar tests

```bat
python -m pytest -q
```

Última línea de resultados confirmada: `618 passed, 20 skipped` (baseline P10.4 con FTS habilitado).

Las pruebas cubren normalización, validaciones, excepciones, inmutabilidad, deduplicación, estadísticas, modelos `dataclass`, JSON/JSONL, fragmentación, lectura S3 simulada, cierre de recursos, límite de tamaño, filtrado de eventos, orquestación y el handler Lambda con dependencias simuladas.

### Preparar el artefacto Lambda y validar SAM

```bat
python scripts/prepare_lambda.py
sam validate --lint -t template.yaml --region us-east-1 --profile eka-dev
sam build
```

`scripts/prepare_lambda.py` reconstruye `build/lambda/` con un conjunto explícito de diez módulos de ingesta, sus `__init__.py` y `requirements.txt`. SAM utiliza `CodeUri: build/lambda`; los tests, los workflows y la documentación no forman parte del artefacto revisado.

> **No guardar archivos manuales en `build/lambda/`:** el script recrea esa carpeta. Los comandos anteriores preparan y validan el código; **no realizan un despliegue real**.

## Empaquetado Python

Instalar en modo editable en cada entorno existente: `python -m pip install -e . --no-deps` después de instalar sus dependencias. `pyproject.toml` declara extras `aws`, `db`, `dev` y `ml`. Para ML conservar la instalación CPU desde el índice de PyTorch indicada en `requirements-embeddings.txt`; no instalar ML en Lambda ni en CI. Los scripts y datasets siguen en el repositorio y se ejecutan desde su raíz. El wheel distribuye los módulos `eka`, no los scripts de laboratorio ni los datasets.

Construir con `python -m build --wheel` y verificar desde fuera del repositorio con `scripts/check_package_install.py` (instalar el wheel y las dependencias AWS en el entorno aislado). Véase [arquitectura de paquetes](docs/package_architecture.md).

## Integración con AWS

### Infraestructura declarada en `template.yaml`

| Recurso | Configuración preparada |
| --- | --- |
| Bucket S3 de ingesta | Nombre derivado de stack, región y cuenta; cifrado SSE-S3; bloqueo completo de acceso público |
| Notificaciones S3 | Eventos `s3:ObjectCreated:*` filtrados por `incoming/` y sufijos `.json` / `.jsonl` |
| Función Lambda | Python 3.12, 256 MiB, timeout de 30 s |
| Permisos de ejecución | Rol IAM existente con lectura de `incoming/*`, escritura de resultados `processed/*` y logs |
| CloudWatch Logs | Grupo de logs dedicado con retención de 7 días |
| Outputs del stack | Nombre del bucket de entrada y nombre de la función |

La plantilla fue ajustada localmente para referenciar el rol preexistente `eka-lambda-ingestion-dev` mediante `Role`, en lugar de crear automáticamente otro rol. La política `Policies` de la función se eliminó de la versión local validada; sus privilegios residen en el rol IAM externo. Esta dependencia **debe provisionarse antes** de crear el stack.

### Recursos realmente configurados en la cuenta de laboratorio

- Cuenta personal con MFA y plan gratuito; identidad de desarrollo IAM independiente del usuario raíz.
- Perfil local `eka-dev`, región `us-east-1`, autenticación mediante `aws login` y credenciales temporales; identidad comprobada con STS.
- Roles IAM separados para la ejecución de Lambda (`eka-lambda-ingestion-dev`) y CloudFormation (`eka-cfn-execution-dev`), con políticas específicas del laboratorio.
- Políticas de desarrollo separadas para CloudFormation y para el bucket de artefactos SAM.
- Bucket **privado de artefactos de despliegue SAM** creado y verificado con los cuatro controles de acceso público activados, cifrado SSE-S3 (`AES256`) y región `us-east-1` (`LocationConstraint: null` en esa región).
- Presupuesto mensual de costes, configurado para **excluir créditos promocionales**, con dos umbrales de alerta y destinatario verificado.

**Verificado en P7.7:** stack de ingesta actualizado, notificaciones, logs y persistencia inmutable. La refactorización no modifica el stack desplegado hasta una actualización explícita.

### Convenciones del laboratorio

| Concepto | Ejemplo o convención |
| --- | --- |
| Región | `us-east-1` |
| Perfil CLI local | `eka-dev` |
| Stack previsto | `eka-ingestion-dev` |
| Bucket de artefactos SAM | `eka-sam-artifacts-us-east-1-<ACCOUNT_ID>` |
| Bucket de entrada previsto | `${AWS::StackName}-${AWS::Region}-${AWS::AccountId}-input` |
| Prefix de documentos | `incoming/` |

`<ACCOUNT_ID>` y los pseudoparámetros son marcadores: **nunca publicar el identificador real de cuenta, credenciales, URLs de autorización, claves ni datos personales en el repositorio**.

### Puerta de salida antes de cada despliegue

El despliegue **no es automático**. Antes de ejecutar `sam deploy` se debe:

1. Revisar las políticas efectivas del usuario y del rol de servicio de CloudFormation, los permisos de carga del bucket de artefactos y el `iam:PassRole` limitado al rol Lambda.
2. Confirmar cuenta/identidad con STS, región, nombre del stack y presupuesto/alertas.
3. Revisar la cuota de concurrencia disponible para Lambda.
4. Repetir `pytest`, preparación del artefacto, `sam validate --lint` y `sam build`.
5. Inspeccionar el *change set* de CloudFormation antes de confirmar cambios.
6. Realizar las primeras pruebas **solo con documentos sintéticos**, inspeccionar CloudWatch y registrar resultados verificables.
7. Preparar la limpieza del stack, objetos S3, roles administrados externamente y artefactos temporales.

**La configuración IAM del laboratorio se ha realizado parcialmente fuera de la plantilla SAM**. La automatización completa y reproducible de esos roles y políticas está pendiente de una siguiente iteración de infraestructura como código.

## Seguridad y control de costes

- Autenticación multifactor y separación entre la identidad raíz y la de desarrollo.
- Credenciales temporales mediante AWS CLI; no se usan *access keys* permanentes de root.
- IAM de mínimo privilegio y separación de usuario de despliegue, rol de CloudFormation y rol de ejecución Lambda.
- Buckets privados con bloqueo de acceso público y cifrado en reposo.
- Lectura de Lambda limitada a `incoming/*` y escritura de resultados a `processed/*`.
- Retención de logs acotada y tamaño máximo de lectura por objeto.
- Presupuesto de laboratorio y alertas verificadas. **Un presupuesto alerta, pero no detiene automáticamente el consumo ni garantiza la ausencia de cargos.**
- No subir documentos de empresas, secretos, tokens, archivos `.aws/`, datos personales ni información confidencial a una cuenta de laboratorio o a GitHub.
- Toda prueba cloud debe usar archivos ficticios y un procedimiento explícito de limpieza.

## Limitaciones conocidas

- La persistencia inmutable no garantiza ejecución exactly-once.
- No hay cola SQS, DLQ ni reconciliación implementadas.
- La lectura S3 actual no es *streaming* de extremo a extremo.
- El chunking es por palabras, no por tokens de modelos LLM.
- La generación con LLM, RAG completo, API y agentes siguen pendientes.
- No se dispone de una cifra de cobertura de tests confirmada.
- La infraestructura de identidades y permisos de AWS aún no es reproducible enteramente desde código.

## Hoja de ruta

| Etapa | Objetivo | Estado |
| --- | --- | --- |
| P0–P6 | Fundamentos Python y procesamiento documental | Completado |
| P7.1–P7.3 | Eventos S3, seguridad IAM, clientes simulados y orquestación | Completado |
| P7.4 · Desarrollo local | Lambda, SAM, empaquetado y pruebas | Completado |
| P7.4 · Laboratorio AWS | Cuenta, MFA, IAM, CLI, presupuesto y artefactos SAM | Configurado |
| P7.4–P7.7 | Despliegue, observabilidad, persistencia e idempotencia | Completado |
| Futuro | SQS/DLQ y reconciliación | Planificado |
| P8–P10.4 | Embeddings, almacenamiento vectorial, retrieval y reranking | Completado |
| Hito de ingeniería | Refactorización y empaquetado | En validación |
| Siguiente | Pipeline RAG, evaluación y servicio de consulta | Planificado |
| Futuro | API, agentes/herramientas y automatización IaC/CI-CD | Planificado |

El uso futuro de servicios como DynamoDB, SQS, EventBridge, Bedrock o Step Functions se decidirá a partir de requisitos concretos; su inclusión en esta hoja de ruta **no implica que estén desplegados**.

## Criterios de verificación del MVP

- [x] Pipeline Python y adaptador S3 probados localmente.
- [x] 618 tests aprobados y 20 omitidos en P10.4.
- [x] CI de Python 3.12 y 3.13 verificada.
- [x] `sam validate --lint` y `sam build` completados.
- [x] Acceso AWS con MFA y perfil CLI temporal comprobado.
- [x] Roles de Lambda y CloudFormation configurados en el laboratorio.
- [x] Presupuesto y alertas con destinatario verificado.
- [x] Bucket privado de artefactos SAM creado y validado.
- [ ] Permisos efectivos y paquete del despliegue revisados de extremo a extremo.
- [x] *Change set* revisado y stack CloudFormation desplegado en P7.7.
- [x] Bucket de entrada y Lambda creados mediante la plantilla.
- [x] Notificaciones S3 y logs CloudWatch verificados en AWS.
- [x] Archivo sintético procesado correctamente con estadísticas comprobadas.
- [ ] Limpieza y eliminación de recursos del laboratorio comprobadas.

---

**Principio del proyecto:** documentar únicamente capacidades implementadas y comportamientos comprobados. La evolución hacia GenAI/RAG se basará en incrementos pequeños, tests, seguridad, trazabilidad y despliegues reproducibles.

### Ingestion Observability

The AWS Lambda ingestion handler emits an ingestion summary containing aggregated document-processing statistics for each successfully completed invocation.

The summary includes:

- Number of processed S3 objects.
- Total documents processed.
- Unique documents within individual input batches.
- Duplicate documents detected within individual input batches.

Example log output:

```json
{
  "event": "ingestion_completed",
  "processed_objects": 2,
  "documents": {
    "total": 5,
    "unique": 4,
    "duplicates": 1
  }
}
```

Statistics are aggregated across processed objects. Global cross-object deduplication and persistent idempotency are not yet implemented.

Automated observability tests verify:

- Aggregation across multiple JSON and JSONL objects.
- Empty ingestion events.
- Exception propagation without misleading success logs.

The project currently has 137 passing automated tests, including 23 S3 ingestion tests.

The initial AWS ingestion pipeline has been validated with real JSON and JSONL uploads. Cloud validation of the enhanced ingestion summary remains pending.


### Document Persistence and Deterministic Identity

The ingestion pipeline supports optional persistence of normalized documents and chunks as versioned JSON artifacts in Amazon S3.

Key capabilities:

- Deterministic SHA-256 document identifiers.
- Stable chunk identifiers derived from document identity, chunk position, and content.
- Reuse of the existing document normalization and chunking modules.
- UTF-8 JSON serialization.
- Source metadata and ingestion statistics.
- Encrypted S3 writes under the `processed/` prefix.
- Feature flag controlled through `PERSIST_RESULTS`.
- Automated tests using simulated S3 clients.

The current persistence schema uses version 1 and a fixed chunking strategy of 100 words with a 20-word overlap.

Persistence is disabled by default. AWS activation and cloud validation are pending.

Deterministic output keys allow repeat processing to overwrite the corresponding source artifact. Persistent idempotency, concurrency control, and event ordering protection are planned for a subsequent increment.

### AWS Observability

The ingestion summary introduced in P7.5 has been successfully deployed and validated in AWS CloudWatch using a synthetic batch containing duplicate documents.

### AWS Immutable persistence
Immutable persistence has been deployed and validated in AWS using three controlled S3 ingestion operations: initial content, repeated content, and modified content under the same source key.

The validation confirmed conditional write behavior, duplicate artifact detection, preservation of distinct content-addressed artifacts, and SHA-256 integrity verification.

The project provides artifact-level write idempotency, not exactly-once execution or source-event ordering guarantees.

The project currently contains 165 passing automated tests, with continuous integration on Python 3.12 and 3.13.


### Local Neural Embeddings and Semantic Evaluation

The project integrates a multilingual Sentence Transformer through its provider-independent embedding architecture.

- Model: paraphrase-multilingual-MiniLM-L12-v2.
- 384-dimensional embeddings.
- CPU-based local inference.
- Explicit model revision and embedding configuration.
- Token-length validation to prevent silent truncation.
- Optional inference dependencies isolated from the ingestion runtime.
- Reproducible bilingual semantic retrieval benchmark.
- Hit Rate@1, Hit Rate@3 and Mean Reciprocal Rank evaluation.
- Unit testing without downloading neural models during CI.

The evaluation uses Spanish queries and English technical documents as an initial cross-lingual retrieval smoke benchmark. Its small dataset is not intended to establish general retrieval accuracy.

The primary objective is to demonstrate practical GenAI engineering competencies, including model integration, architecture, reproducibility and semantic evaluation.

### Managed Embeddings with Amazon Bedrock

The project integrates Amazon Titan Text Embeddings V2 through the existing provider-independent architecture.

Key engineering capabilities:

- Managed neural inference using the Bedrock Runtime API.
- Configurable embedding dimensions.
- Dependency injection and isolated unit testing.
- Explicit request budgets and controlled inference execution.
- Input and response validation.
- Token consumption and request latency tracking.
- Estimated inference costs.
- Reproducible comparison against the local multilingual embedding baseline.
- Least-privilege AWS IAM authorization.

The benchmark evaluates both providers using the same bilingual retrieval dataset.

Embedding spaces remain isolated by model identity and configuration. Vector persistence, indexing, and embedding caching will be introduced in subsequent increments.

### Relational Data Persistence Foundation

The project introduces PostgreSQL as the relational persistence layer for its GenAI knowledge pipeline.

Key capabilities:

- Reproducible local PostgreSQL 17 environment using Docker Compose.
- Persistent database storage through Docker volumes.
- Local-only database network exposure.
- Relational modeling of documents, chunks, and embedding model metadata.
- Primary keys, foreign keys, unique constraints, and check constraints.
- Transaction management and rollback validation.
- SQL joins, aggregations, filtering, and grouping.
- Reproducible schema initialization and demonstration datasets.
- Automated SQL constraint validation.

Amazon S3 remains the object storage layer, while PostgreSQL provides structured persistence and relational integrity.

The database foundation prepares the project for Python repository integration, pgvector storage, semantic retrieval, and embedding caching.

Cloud database deployment using Amazon RDS is deferred until the local architecture has been implemented and validated.

### Transactional PostgreSQL Persistence

The project integrates its document processing pipeline with PostgreSQL through a repository-based persistence architecture.

Key capabilities:

- PostgreSQL connectivity using psycopg 3.
- Externalized database connection configuration.
- Least-privilege application database roles.
- Repository contracts and dependency injection.
- Parameterized SQL queries.
- Deterministic document and chunk identity validation.
- Transactional artifact persistence.
- Idempotent inserts and explicit conflict detection.
- Rollback on persistence failures.
- Independent unit and PostgreSQL integration testing.
- Automated database validation through GitHub Actions.

The persistence layer reuses the immutable document artifacts introduced during the AWS Serverless Engineering phase.

PostgreSQL integration tests run against an isolated database service in CI, independently from the standard Python test matrix.

Vector persistence, embedding caching, and semantic retrieval will be introduced in subsequent increments.

### Vector Persistence and Exact Semantic Retrieval

The project extends its PostgreSQL persistence architecture with pgvector, enabling persistent neural embeddings and exact semantic retrieval.

Key engineering capabilities:

- Multi-model vector storage with variable dimensions.
- Composite embedding identity using chunk and model identifiers.
- Database-enforced dimensional and referential integrity.
- Float32 vector validation and normalization checks.
- Immutable, idempotent embedding persistence.
- Explicit model-space isolation.
- Parameterized cosine-distance Top-K retrieval.
- Deterministic ranking and document metadata recovery.
- Reproducible comparison between Python and PostgreSQL retrieval.
- Automated vector constraint and database integration testing.

The retrieval benchmark reuses the multilingual MiniLM model and bilingual evaluation corpus introduced during the embedding engineering phase.

Exact nearest-neighbor search establishes the baseline for subsequent HNSW and IVFFlat approximate search experiments.

The implementation runs locally without additional AWS inference or managed database costs.

### Approximate Nearest Neighbor Benchmarking

The project introduces a reproducible vector search benchmarking framework for PostgreSQL and pgvector.

The benchmark compares exact nearest-neighbor search against HNSW and IVFFlat indexes using a controlled synthetic dataset of 20,000 vectors with 384 dimensions and 30 query vectors.

Engineering capabilities:

- Exact nearest-neighbor ground truth.
- HNSW and IVFFlat index construction.
- Configurable search parameters.
- Recall@K evaluation.
- Nearest-rank latency percentiles.
- Query speedup measurement.
- Index construction time and storage measurement.
- Automated execution plan verification.
- Dataset integrity and uniqueness validation.
- Transactional isolation of experimental indexes.
- Reproducible JSON benchmark reports.
- Automated unit and database integration testing.

The benchmark evaluates retrieval infrastructure independently from neural embedding quality.

Synthetic vectors are used to avoid additional cloud inference costs. Benchmark results inform index selection without prematurely replacing the existing exact retrieval implementation.

Actual performance depends on vector distribution, database configuration, hardware, workload, and concurrency.

### Distributed Embedding Cache and Concurrency Control

The project introduces a persistent PostgreSQL-backed embedding cache that extends the existing embedding provider abstraction through the Decorator Pattern.

Key engineering capabilities:

- Content-addressable cache identity using SHA-256.
- Model-aware and scope-aware embedding reuse.
- Atomic work claims using PostgreSQL conditional writes.
- Lease expiration and abandoned work recovery.
- Generation-based fencing tokens.
- Protection against stale worker publication.
- Bounded retry and polling policies with jitter.
- Batch deduplication with output order preservation.
- Short database transactions separated from external inference.
- Concurrent cache validation and reproducible performance reports.
- Automated unit, SQL constraint, and PostgreSQL integration testing.

The implementation reduces redundant inference requests while preserving model compatibility and document provenance.

It explicitly distinguishes idempotent persistence from exactly-once external inference guarantees.

The concurrency benchmark uses a simulated embedding provider without additional AWS inference costs.

See [Embedding Cache Architecture](docs/embedding_cache.md) for implementation details, guarantees, limitations, and local validation instructions.

### End-to-End Document-to-Vector Pipeline

The project integrates document processing, persistent embedding caching, neural inference, relational persistence, and exact vector retrieval through a dependency-injected pipeline orchestrator.

Engineering capabilities:

- Versioned document artifact validation.
- SHA-256 artifact identity compatible with immutable S3 persistence.
- Document and chunk identity preservation.
- Persistent artifact-to-document lineage.
- Independent execution identifiers and audit history.
- Model-aware embedding reuse.
- Short, independent database transactions.
- Partial failure recovery through safe replay.
- Stage-level execution timing.
- Idempotent document and embedding persistence.
- Multi-model vector isolation.
- End-to-end validation with simulated and local neural embedding providers.

The pipeline explicitly distinguishes successful persistence from exactly-once external inference guarantees.

The integration benchmark demonstrates recovery after an injected vector persistence failure without repeating previously cached inference operations.

See [Document Pipeline Architecture](docs/document_pipeline.md) for implementation details, recovery guarantees, validation instructions, and known limitations.

### Information Retrieval and Lexical Search

The project implements a foundational lexical retrieval engine using an inverted index, technical identifier-aware tokenization, Boolean retrieval and deterministic term-frequency ranking.

A versioned AWS knowledge corpus and manually labeled evaluation queries provide a reproducible baseline for comparing lexical, dense and hybrid retrieval strategies.

Reusable evaluation metrics include Precision@K, Recall@K, Hit Rate@K, MRR and nDCG.

See [Lexical Retrieval Architecture](docs/lexical_retrieval.md) for implementation details, evaluation instructions and known limitations.

### Advanced Lexical Retrieval

Enterprise Knowledge AI supports TF-IDF, configurable BM25 and PostgreSQL Full-Text Search.

PostgreSQL document chunks include automatically generated text search vectors and a GIN index for persistent lexical retrieval.

A comparative benchmark evaluates TF, TF-IDF, BM25 and native PostgreSQL ranking functions against the same versioned AWS knowledge corpus.

See [Advanced Lexical Retrieval](docs/lexical_ranking.md) for implementation details, benchmark instructions and architectural limitations.

## Hybrid Retrieval and Reciprocal Rank Fusion

The retrieval layer combines BM25 or PostgreSQL Full-Text Search with exact pgvector semantic retrieval using local multilingual MiniLM embeddings.

- Unified chunk-level retrieval contracts and adapter-based architecture.
- Standard and weighted Reciprocal Rank Fusion (RRF).
- Deterministic ranking, deduplication and score provenance.
- Explicit candidate scoping across lexical and dense retrieval.
- Strict error propagation and model identity validation.
- Reproducible evaluation across seven retrieval configurations using Precision@K, Recall@K, MRR, nDCG and retrieval latency.
- Unit and PostgreSQL integration tests executed through GitHub Actions.

Documentation: [Hybrid Retrieval](docs/hybrid_retrieval.md)

Benchmark: [Hybrid Retrieval Report](reports/hybrid_retrieval.json)

## Cross-Encoder Reranking

The retrieval pipeline supports a second-stage neural reranker
using BAAI/bge-reranker-v2-m3.

Features:

- Provider-independent reranking contract.
- Local CPU inference with pinned model revision.
- Strict token-limit and score validation.
- Preservation of original RRF scores and provenance.
- Deterministic ranking and tie-breaking.
- Paired RRF versus Cross-Encoder evaluation.
- Candidate-depth experiments at 5, 10 and 20 candidates.
- Unit tests and PostgreSQL integration tests.
- No additional AWS inference costs for local evaluation.

See [Cross-Encoder Reranking](docs/reranking.md)
for architecture, reproduction instructions and limitations.

Benchmark results: [Reranking Report](reports/reranking.json).
### Advanced retrieval evaluation

P10.5 adds AP/MAP, graded relevance, paired family bootstrap, per-category error analysis, answerability metrics, Pareto selection and illustrative regression gates. See [Advanced retrieval evaluation](docs/advanced_retrieval_evaluation.md) for reproducible local experiments and limitations.
