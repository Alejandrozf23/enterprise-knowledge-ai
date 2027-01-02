"""Check installed module inventory and cheap base package import."""
import argparse
import importlib.util
import sys

EXPECTED = (
    "eka.evaluation.generative_models",
    "eka.evaluation.generative_metrics",
    "eka.evaluation.entailment_provider",
    "eka.evaluation.generative_evaluator",
    "eka.evaluation.generative_gates",
    "eka.infrastructure.ml.local_nli_provider",
    "eka.application.rag_models",
    "eka.application.rag_service",
    "eka.application.rag_telemetry",
    "eka.application.rag_factory",
    "eka.generation.generation_models",
    "eka.generation.generation_errors",
    "eka.generation.llm_provider",
    "eka.generation.generation_cost",
    "eka.infrastructure.aws.bedrock_llm_provider",
    "eka.prompting.prompt_models",
    "eka.prompting.prompt_templates",
    "eka.prompting.prompt_builder",
    "eka.prompting.response_contract",

    "eka.context.context_models",
    "eka.context.token_counter",
    "eka.context.token_budget",
    "eka.context.context_assembler",
    "eka.evaluation.context_metrics",
    "eka.application.document_pipeline",
    "eka.application.pipeline_models",
    "eka.application.pipeline_repository",
    "eka.documents.document_batch_validator",
    "eka.documents.document_chunking",
    "eka.documents.document_collection_processor",
    "eka.documents.document_identity",
    "eka.documents.document_ingestion",
    "eka.documents.document_models",
    "eka.documents.document_normalizer",
    "eka.embeddings.cached_embedding_provider",
    "eka.embeddings.document_embedding",
    "eka.embeddings.embedding_cache",
    "eka.embeddings.embedding_models",
    "eka.embeddings.embedding_provider",
    "eka.embeddings.embedding_repository",
    "eka.embeddings.vector_math",
    "eka.evaluation.ann_benchmark",
    "eka.evaluation.ann_metrics",
    "eka.evaluation.retrieval_metrics",
    "eka.evaluation.advanced_metrics",
    "eka.evaluation.bootstrap",
    "eka.evaluation.evaluation_dataset",
    "eka.evaluation.paired_evaluation",
    "eka.evaluation.pareto",
    "eka.evaluation.regression_gates",
    "eka.infrastructure.aws.bedrock_embedding_provider",
    "eka.infrastructure.aws.document_persistence",
    "eka.infrastructure.aws.lambda_handler",
    "eka.infrastructure.aws.s3_ingestion",
    "eka.infrastructure.ml.local_embedding_provider",
    "eka.infrastructure.ml.local_reranker_provider",
    "eka.infrastructure.postgres.database_config",
    "eka.infrastructure.postgres.postgres_document_repository",
    "eka.infrastructure.postgres.postgres_embedding_cache_repository",
    "eka.infrastructure.postgres.postgres_embedding_repository",
    "eka.infrastructure.postgres.postgres_lexical_repository",
    "eka.infrastructure.postgres.postgres_pipeline_repository",
    "eka.persistence.document_persistence_service",
    "eka.persistence.document_repository",
    "eka.reranking.reranker_provider",
    "eka.reranking.reranking_models",
    "eka.reranking.reranking_retriever",
    "eka.retrieval.hybrid_retriever",
    "eka.retrieval.lexical_index",
    "eka.retrieval.lexical_ranking",
    "eka.retrieval.rank_fusion",
    "eka.retrieval.retrieval_adapters",
    "eka.retrieval.retrieval_models",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-only", action="store_true", help="Skip AWS-dependent smoke test")
    args = parser.parse_args()
    import eka
    assert not any(name in sys.modules for name in ("torch", "transformers", "sentence_transformers", "psycopg", "boto3"))
    for name in EXPECTED:
        if importlib.util.find_spec(name) is None:
            raise RuntimeError(f"Missing packaged module: {name}")
    from eka.embeddings.vector_math import cosine_similarity
    assert abs(cosine_similarity([1, 0], [1, 0]) - 1.0) < 1e-12
    if not args.core_only:
        from eka.infrastructure.aws.lambda_handler import lambda_handler
        assert lambda_handler({"Event": "s3:TestEvent"}, None) == {"processed_objects": 0, "results": []}
    print("PACKAGE INSTALL VALIDATION PASSED:", eka.__file__, len(EXPECTED), "modules")


if __name__ == "__main__":
    main()
