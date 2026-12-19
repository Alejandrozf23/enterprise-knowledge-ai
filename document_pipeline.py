from dataclasses import dataclass
from time import perf_counter

from document_embedding import embed_artifact
from document_persistence_service import artifact_rows
from document_repository import DocumentRepository
from embedding_provider import EmbeddingProvider
from embedding_repository import EmbeddingRepository, ModelSpec


@dataclass(frozen=True)
class PipelineReport:
    model_id: str
    document_count: int
    chunk_count: int
    embedding_count: int
    duration_ms: float


class DocumentPipeline:
    def __init__(
        self,
        document_repository: DocumentRepository,
        embedding_repository: EmbeddingRepository,
        provider: EmbeddingProvider,
        model: ModelSpec,
    ):
        self.document_repository = document_repository
        self.embedding_repository = embedding_repository
        self.provider = provider
        self.model = model

    def process(
        self,
        artifact: dict,
        *,
        batch_size: int = 32,
    ) -> PipelineReport:
        started_at = perf_counter()

        if type(batch_size) is not int:
            raise TypeError("batch_size must be an integer, not a boolean")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if self.provider.model_id != self.model.model_id:
            raise ValueError("Provider and model IDs do not match")
        if self.provider.dimensions != self.model.dimensions:
            raise ValueError("Provider and model dimensions do not match")

        documents, chunks = artifact_rows(artifact)

        self.document_repository.save_artifact(artifact)

        records = embed_artifact(
            documents,
            chunks,
            self.provider,
            self.model,
            batch_size=batch_size,
        )
        self.embedding_repository.save(self.model, records)

        duration_ms = (perf_counter() - started_at) * 1000

        return PipelineReport(
            model_id=self.model.model_id,
            document_count=len(documents),
            chunk_count=len(chunks),
            embedding_count=len(records),
            duration_ms=duration_ms,
        )