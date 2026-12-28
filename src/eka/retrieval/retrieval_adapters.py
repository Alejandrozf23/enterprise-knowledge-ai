from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING

from eka.retrieval.retrieval_models import ChunkMetadata, RetrievalHit, has_query, validate_limit

if TYPE_CHECKING:
    from eka.embeddings.embedding_provider import EmbeddingProvider
    from eka.embeddings.embedding_repository import EmbeddingRepository, ModelSpec


def _copy_catalog(catalog: Mapping[str, ChunkMetadata]) -> dict[str, ChunkMetadata]:
    if not isinstance(catalog, Mapping):
        raise TypeError("catalog must be a mapping")
    copied = dict(catalog)
    for identifier, item in copied.items():
        if not isinstance(item, ChunkMetadata):
            raise TypeError("catalog values must be ChunkMetadata")
        if identifier != item.chunk_id:
            raise ValueError("catalog key/chunk identity mismatch")
    return copied


def _name(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError("retriever name must be a string")
    if not name.strip():
        raise ValueError("retriever name must not be empty")
    return name


def _lookup(catalog, chunk_id, content):
    if chunk_id not in catalog:
        raise ValueError("retriever returned a chunk outside its scope")
    metadata = catalog[chunk_id]
    if content != metadata.content:
        raise ValueError("retriever returned conflicting chunk content")
    return metadata


class LexicalRetrieverAdapter:
    """Adapt a *pre-scoped* lexical search callable.

    Existing RankedSearchHit.document_id carries the indexed chunk key, not
    the parent document identity. The catalog supplies the actual document ID.
    For PostgreSQL use from_postgres_fts; do not pass an unscoped public search.
    """

    def __init__(self, search, catalog: Mapping[str, ChunkMetadata], *, name: str):
        if not callable(search):
            raise TypeError("search must be callable")
        self._catalog = _copy_catalog(catalog)
        self._search = search
        self._name = _name(name)

    @classmethod
    def from_bm25(cls, catalog, *, k1=1.2, b=0.75, name="bm25"):
        from eka.retrieval.lexical_ranking import RankedLexicalIndex

        scope = _copy_catalog(catalog)
        index = RankedLexicalIndex({cid: meta.content for cid, meta in scope.items()})
        return cls(partial(index.search_bm25, k1=k1, b=b), scope, name=name)

    @classmethod
    def from_postgres_fts(cls, repository, catalog, *, ranking="rank", name="fts"):
        scope = _copy_catalog(catalog)
        # Apply scope inside the SQL query, before LIMIT, not after retrieval.
        search = partial(repository.search, ranking=ranking, chunk_ids=tuple(scope))
        return cls(search, scope, name=name)

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievalHit]:
        validate_limit(top_k)
        if not has_query(query) or not self._catalog:
            return []
        hits = self._search(query, top_k=top_k)
        if len(hits) > top_k:
            raise ValueError("lexical retriever exceeded candidate limit")
        result = []
        seen = set()
        for hit in hits:
            chunk_id = hit.document_id  # legacy RankedSearchHit contract
            meta = _lookup(self._catalog, chunk_id, hit.content)
            if chunk_id in seen:
                raise ValueError("duplicate lexical candidate")
            seen.add(chunk_id)
            result.append(RetrievalHit(chunk_id, meta.document_id, meta.content,
                                       hit.score, self._name))
        return result


class DenseRetrieverAdapter:
    """Generate one query vector and search the matching model and chunk scope."""

    def __init__(
        self,
        provider: "EmbeddingProvider",
        repository: "EmbeddingRepository",
        model: "ModelSpec",
        catalog: Mapping[str, ChunkMetadata],
        *,
        name: str = "dense",
    ):
        self._catalog = _copy_catalog(catalog)
        self._provider = provider
        self._repository = repository
        self._model = model
        self._name = _name(name)
        self._check_model()

    def _check_model(self) -> None:
        if (self._provider.model_id, self._provider.dimensions) != (
            self._model.model_id, self._model.dimensions
        ):
            raise ValueError("query provider/model mismatch")

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievalHit]:
        validate_limit(top_k)
        if not has_query(query) or not self._catalog:
            return []
        self._check_model()
        vectors = self._provider.embed([query])
        if not isinstance(vectors, (list, tuple)) or len(vectors) != 1:
            raise ValueError("expected exactly one query embedding")
        self._check_model()
        vector = self._model.vector(vectors[0])
        hits = self._repository.search(
            self._model, vector, top_k=top_k, chunk_ids=tuple(self._catalog)
        )
        if len(hits) > top_k:
            raise ValueError("dense retriever exceeded candidate limit")
        result = []
        seen = set()
        for hit in hits:
            meta = _lookup(self._catalog, hit.chunk_id, hit.content)
            if hit.document_id != meta.document_id:
                raise ValueError("retriever returned conflicting document identity")
            if hit.chunk_id in seen:
                raise ValueError("duplicate dense candidate")
            seen.add(hit.chunk_id)
            result.append(RetrievalHit(hit.chunk_id, hit.document_id, hit.content,
                                       hit.similarity, self._name))
        return result
