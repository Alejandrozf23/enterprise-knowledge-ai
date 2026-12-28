from dataclasses import dataclass
from time import perf_counter
import logging
from uuid import uuid4
from eka.application.pipeline_models import validate_artifact
from eka.application.pipeline_repository import PipelineRepository

logger = logging.getLogger("document_pipeline")

from eka.embeddings.document_embedding import embed_artifact
from eka.persistence.document_repository import DocumentRepository
from eka.embeddings.embedding_provider import EmbeddingProvider
from eka.embeddings.embedding_repository import EmbeddingRepository, ModelSpec


@dataclass(frozen=True)
class PipelineReport:
    model_id: str
    document_count: int
    chunk_count: int
    embedding_count: int
    duration_ms: float
    artifact_id: str
    run_id: str
    durations_ms: dict


class DocumentPipeline:
    def __init__(
        self,
        document_repository: DocumentRepository,
        embedding_repository: EmbeddingRepository,
        provider: EmbeddingProvider,
        model: ModelSpec,
        *,
        audit: PipelineRepository | None = None,
    ):
        self.document_repository = document_repository
        self.embedding_repository = embedding_repository
        self.provider = provider
        self.model = model
        self.audit = audit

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

        artifact_id, documents, chunks = validate_artifact(artifact)
        run_id = uuid4()
        durations = {"validation": (perf_counter() - started_at) * 1000}
        if self.audit is not None:
            self.audit.start(run_id, artifact_id, artifact, self.model)

        stage = "documents"
        stage_started = perf_counter()
        try:
            self.document_repository.save_artifact(artifact)
            durations[stage] = (perf_counter() - stage_started) * 1000
            stage = "lineage"
            stage_started = perf_counter()
            if self.audit is not None:
                self.audit.link_documents(artifact_id, [row[0] for row in documents])
            durations[stage] = (perf_counter() - stage_started) * 1000
            stage = "embeddings"
            stage_started = perf_counter()
            records = embed_artifact(artifact, self.provider, batch_size=batch_size)
            if len(records) != len(chunks):
                raise ValueError("embedding coverage mismatch")
            durations[stage] = (perf_counter() - stage_started) * 1000
            stage = "vector_persistence"
            stage_started = perf_counter()
            self.embedding_repository.save(self.model, records)
            durations[stage] = (perf_counter() - stage_started) * 1000
        except Exception as exc:
            durations[stage] = (perf_counter() - stage_started) * 1000
            if self.audit is not None:
                try:
                    self.audit.finish(run_id, status="FAILED", failed_stage=stage,
                                      error_type=type(exc).__name__, durations=durations)
                except Exception:
                    logger.warning("pipeline failure audit could not be persisted: run_id=%s", run_id)
            raise
        # A final audit failure is not a vector persistence failure. Propagate it;
        # a later replay can reconcile already committed data.
        if self.audit is not None:
            self.audit.finish(run_id, status="COMPLETED", failed_stage=None,
                              error_type=None, durations=durations)
        return PipelineReport(
            model_id=self.model.model_id,
            document_count=len(documents),
            chunk_count=len(chunks),
            embedding_count=len(records),
            duration_ms=(perf_counter() - started_at) * 1000,
            artifact_id=artifact_id,
            run_id=str(run_id),
            durations_ms=durations,
        )
