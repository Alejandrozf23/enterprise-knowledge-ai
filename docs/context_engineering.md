# Context engineering (P11.1)

The assembler accepts ranked `RetrievalHit`, `FusedHit`, or `RerankedHit`
objects through a structural protocol. It expects authorized, in-scope
candidates; it does not perform authorization or document version filtering.
It does not invoke an LLM or access the network.

```python
from eka.context.context_assembler import ContextAssembler
from eka.context.token_budget import TokenBudget
from eka.context.token_counter import WordCounter
from eka.retrieval.retrieval_models import ChunkMetadata

budget = TokenBudget(window=100, system=20, query=10, output=30, safety=5)
hits = [ChunkMetadata('chunk-1', 'doc-1', 'Amazon S3 stores objects.')]
bundle = ContextAssembler(WordCounter()).assemble(hits, token_budget=budget.available)
assert bundle.status == 'READY'
assert bundle.token_count <= bundle.token_budget
```

The whitespace counter is a teaching proxy only. A model-specific counter and
full request accounting (including framing) must be added before generation.
Budget reservations assume a shared input/output window; providers may use
other limits. Counter implementations must be deterministic and count the
empty string as zero. Counting the full proposed serialized context avoids
assuming additive token counts. This may be quadratic in candidate count.

The assembler validates all identities before selection, groups exact text
matches (no semantic deduplication), then selects in first-occurrence order,
skipping oversized groups without truncation. Identical content is represented
once; all distinct authorized chunk IDs are preserved in the application-side
source map. Only the primary source is serialized in the model-facing block.
Repeated occurrences of the same chunk retain their first rank. Duplicate count
is input occurrences minus unique text groups; skipped count counts unique
text groups that did not fit. READY means nonempty context, not answerability.
JSON serialization is not a prompt injection defense. No citation correctness
or factual verification is performed here.

## Offline evaluation

```
python -m scripts.evaluate_context_assembly --retrieval-report reports/advanced_retrieval_validation.json --budgets 24 48 96 --output reports/context_assembly.json
```

Replay freezes upstream rankings and verifies dataset digests, so no models,
PostgreSQL, or cloud calls are needed. The test split is deliberately rejected
for strategy development. Budget values are proxy units, not real LLM tokens.
Dataset document IDs stand in for chunk IDs. Relevance is grade >= 2.
Precision is relevant evidence blocks / selected blocks; recall is covered
relevant chunk IDs / all relevant IDs; retention is covered relevant candidate
IDs / relevant candidate IDs. Undefined recall/retention are null; precision
is zero for empty evidence. Aggregate precision excludes unanswerable queries;
recall and retention average defined values only. Duplicate rate measures
input redundancy, not semantic redundancy. Latency measures assembly only;
p95 uses nearest rank. The corpus is tiny and curated, so these are diagnostic
results rather than production SLAs or semantic context-recall scores.
