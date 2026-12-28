# Embedding cache: architecture and local validation

P9.5 introduces a persistent PostgreSQL cache that decorates the existing `EmbeddingProvider` protocol. It is independent of document and chunk persistence: identical model inputs may be reused across documents without discarding their distinct identities.

## Contract and guarantees

- Identity: `(scope, model_id, dimensions, SHA-256(exact UTF-8 input))`. `model_id` must include revision and relevant inference configuration. The scope is selected by trusted application code; this is not tenant authentication or row-level security.
- Claim: short READ COMMITTED transaction with conditional `INSERT ... ON CONFLICT DO UPDATE`; database clock determines lease expiration. A fresh UUID plus generation identifies each owner.
- Inference: outside any DB transaction or connection owned by the cache. Unique texts are processed individually in this initial implementation. The decorator preserves output order and returns independent lists.
- Publish/fail: conditional UPDATE checks owner, generation, PENDING status and a live lease. A stale worker cannot overwrite a newer result or mark its work as failed.
- READY: immutable through the repository API; no automatic TTL. The database role is trusted and can UPDATE the table, so this is not protection against arbitrary SQL from a compromised role.
- FAILED: retry cooldown of one second. Three claims per key maximum (including expired claims); an expired third claim or failed third claim is exhausted. Administrative recovery requires a controlled reset/version change outside the repository. No automatic purge or retry of the external provider inside a failed call.
- Waiters poll with jitter and a per-key wait budget. SQL connection/statement timeouts are separate; this is not an end-to-end hard deadline. A lost lease raises a recoverable exception to the caller; no stale result is returned.
- No heartbeat or batch inference of unique misses in this version; choose a lease longer than measured provider latency and configured retry budget. A crash after a billable call but before commit can still cause repeat inference. This is not exactly-once external execution.
- The cache validates float32 dimensionality, finite components and nonzero vectors; normalization remains part of the provider/model contract. No FK to the model catalog: the cache can be populated before retrieval model registration. Downstream persistence retains its existing validation.
- This experiment uses fake embeddings and separate connections on one host, not production load or actual Bedrock billing. No AWS calls are made.

## Local validation (Windows CMD)

Run from the repository root, using the normal Python environment. Apply 011 **once** as `eka_dev`; 012 is repeatable and rolls back its fixtures.

```cmd
docker compose exec -T postgres psql -U eka_dev -d eka -v ON_ERROR_STOP=1 < sql\011_embedding_cache_schema.sql
docker compose exec -T postgres psql -U eka_dev -d eka -v ON_ERROR_STOP=1 < sql\012_validate_cache_constraints.sql
python -m scripts.evaluate_embedding_cache
python -m pytest -q
```

The benchmark prompts for the local **eka_app** password; no AWS profile is required. It writes `reports/embedding_cache.json`, with one READY row per 10/50-worker experiment, measured latencies including connection/polling overhead, and one simulated provider invocation per experiment. It leaves two synthetic cache rows in distinct randomly named scopes so the result can be inspected. Do not enable integration test flags in the normal local environment: CI provides a disposable database and sets the flags and its own credentials.

## Usage with an existing provider

```python
from cached_embedding_provider import CachedEmbeddingProvider
from eka.infrastructure.postgres.postgres_embedding_cache_repository import PostgresEmbeddingCacheRepository
from eka.embeddings.document_embedding import embed_artifact

# connection_factory returns a fresh psycopg connection as eka_app.
cache = PostgresEmbeddingCacheRepository(connection_factory)
wrapped = CachedEmbeddingProvider(provider, cache, scope='eka-local')
records = embed_artifact(artifact, wrapped)
```

No changes to `document_embedding.py`, the providers, retrieval or AWS deployment are required for this increment. Pipeline-wide adoption, pooling, job orchestration, lease renewal, retention and operational metrics are future work.
