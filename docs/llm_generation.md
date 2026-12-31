# LLM generation

The `LLMProvider` abstraction consumes the existing immutable `PromptRequest`. The AWS adapter maps system/user messages to Converse and uses an explicit preflight strategy before inference. `generate_answer` applies the P11.2 response contract; an allowed citation ID is not proof of factual support. There is no tool execution, streaming, conversation history, prompt caching or automatic model fallback.

## Safety and accounting

The default experimental profile is Nova Micro, 2,048 input tokens, 256 output tokens and five reserved slots per provider instance. Exact mode (the adapter default) uses CountTokens and fails closed. The live CLI explicitly selects estimated mode for Nova Micro in us-east-1 because the service rejected CountTokens with ValidationException. Estimated mode uses the larger of the request proxy and serialized payload bytes plus 128, with an independent 8,192-byte payload cap. This is a heuristic, not a tokenizer or guaranteed upper bound; reported usage is checked again after generation. There is no automatic fallback on remote errors. A slot is consumed before preflight, including failures. The lock coordinates only this instance, not multiple processes or invocations. The CLI uses `total_max_attempts=1` for both operations; callers injecting their own client must configure its retry policy. No global spend guarantee is implied. The adapter retains reported uncached usage on rejected content and exposes potential usage when a paid call fails without valid usage. Technical errors are distinct from semantic abstention. Pricing is an illustrative Standard on-demand assumption, not a bill; reconcile with AWS billing. No raw prompt or exception message is written by the benchmark, but synthetic generated answers and request identifiers are retained. Do not use confidential inputs in the benchmark.

## Reproduce

From the checkout with EKA installed:

```sh
python -m scripts.evaluate_llm_generation
python -m pytest tests/test_generation_models.py tests/test_generation_cost.py tests/test_bedrock_llm_provider.py tests/test_generation_integration.py -q
```

The offline report uses scripted replies, simulated token usage and latency. It tests contracts, not model intelligence. The optional live run uses five synthetic evidence/questions, checks structural validity and expected status, and stops after a technical failure. Review the actual answers manually for semantic correctness and injection resistance; status matches alone are not proof. The report is not a production benchmark.

```sh
python -m scripts.evaluate_llm_generation --run --profile eka-dev --output reports/llm_generation_live_v2.json
```

Before the live run, verify current pricing, AWS authentication and least-privilege permissions (`bedrock:InvokeModel`; `bedrock:CountTokens` only for exact mode) for `arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0`. Do not bypass the selected preflight guard. Remove temporary developer permissions afterward. No SAM deployment or RDS provisioning is required. References: [Converse](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html), [CountTokens](https://docs.aws.amazon.com/bedrock/latest/userguide/count-tokens.html), [pricing](https://aws.amazon.com/bedrock/pricing/).

## Live laboratory evidence

Three isolated Nova Micro Converse calls returned valid JSON; the first two failed the strict contract (status enum and citation element type), and the third passed after explicit schema examples. The successful call reported 345 input tokens, 21 output tokens and 264 ms service latency. These observations are not a quality or latency benchmark. Prompt version 1.1.0 adds examples while preserving the strict validator. Sanitized diagnostics expose operation, provider error code and HTTP status, not raw exception messages.

### Live Amazon Bedrock validation

The generation adapter was validated against Amazon Nova
Micro (`amazon.nova-micro-v1:0`) in `us-east-1`.

| Metric | Observed result |
|---|---:|
| Live inference requests | 5 |
| Structurally valid responses | 5/5 |
| Expected status matches | 4/5 |
| Mean provider latency | 280.4 ms |
| Input tokens | 1,381 |
| Output tokens | 139 |
| Estimated inference cost | $0.000067795 |

The adversarial evidence scenario produced a conservative
abstention instead of the expected answer.

The original evaluation outcome is preserved. This result
does not establish general prompt injection resistance or
groundedness.

Token preflight uses an explicitly configured conservative
estimation strategy because CountTokens is unsupported
for the tested model configuration.

The current implementation is an experimentally validated
generation component, not a production-certified RAG service.