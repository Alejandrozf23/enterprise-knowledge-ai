from eka.application.rag_models import RAGConfig
from eka.application.rag_service import RAGService
from eka.context.context_assembler import ContextAssembler
from eka.prompting.prompt_builder import PromptBuilder
from eka.retrieval.hybrid_retriever import HybridRetriever
from eka.reranking.reranking_retriever import RerankingRetriever


def build_rag_service(retrievers, provider, counter, *, counter_id,
                      config=RAGConfig(), reranker_provider=None, pricing=None,
                      weights=None):
    hybrid = HybridRetriever(retrievers, candidate_k=config.candidate_k, weights=weights)
    reranker = (RerankingRetriever(hybrid, reranker_provider, candidate_k=config.candidate_k)
                if reranker_provider is not None else None)
    return RAGService(hybrid, ContextAssembler(counter), PromptBuilder(counter, counter_id=counter_id),
                      provider, config=config, reranker=reranker, pricing=pricing)
