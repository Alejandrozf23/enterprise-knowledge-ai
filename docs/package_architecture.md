# Package architecture

Structural migration from P10.4 (`f5544b0`). No changes to algorithms, SQL migrations, datasets, benchmark reports or IAM policies are intended.

- `documents`: normalization, validation, models, chunking and identity.
- `embeddings`: vector math, contracts, embedding generation and cache coordination.
- `retrieval` and `reranking`: retrieval contracts, algorithms and orchestration.
- `application`: document-to-vector pipeline and execution audit contracts.
- `persistence`: document repository contract and persistence service.
- `infrastructure`: concrete AWS, PostgreSQL and local ML adapters.
- `evaluation`: IR and ANN metrics and benchmark helpers.

Regular packages have lightweight initializers. Cross-package imports are absolute. The existing logger names remain stable. `scripts/` is the composition/CLI layer and is not included in the wheel. This is a responsibility-based split, not a claim of strict Clean Architecture: existing cross-package dependencies are retained to avoid mixing behavioral redesign with migration.

Lambda `CodeUri` stays `build/lambda`; its new handler is `eka.infrastructure.aws.lambda_handler.lambda_handler`. The explicit allowlist in `scripts/prepare_lambda.py` excludes database and local neural dependencies. The wheel is not the Lambda deployment artifact. The deployed AWS stack is unchanged until a separately reviewed deployment.

## Validation

Install EKA in editable mode in each existing environment with `python -m pip install -e . --no-deps` after installing the appropriate requirements. Build and install a wheel in a fresh environment outside the checkout, and run `scripts/check_package_install.py`. This checks an explicit module inventory, cheap root import and AWS test-event handler (AWS SDK required). Run existing CI workflows and compare the original and new reranking reports by query and configuration, excluding timings. Verify SAM build locally. No cloud deployment is required for this refactor validation.
