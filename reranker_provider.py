from collections.abc import Sequence
from typing import Protocol


class RerankerProvider(Protocol):

    @property
    def model_id(self) -> str:
        ...

    def score(
        self,
        query: str,
        documents: Sequence[str],
    ) -> list[float]:
        ...