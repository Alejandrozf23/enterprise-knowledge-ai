from typing import Protocol


class PersistenceConflict(ValueError):
    """An existing identity has different immutable data."""


class DocumentRepository(Protocol):
    def save_artifact(self, artifact: dict) -> None: ...
