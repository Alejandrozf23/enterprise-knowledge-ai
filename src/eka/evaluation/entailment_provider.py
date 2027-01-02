from typing import Protocol
from eka.evaluation.generative_models import NLIPair, NLIPrediction


class EntailmentProvider(Protocol):
    @property
    def model_id(self) -> str: ...

    def predict(self, pairs: tuple[NLIPair, ...]) -> tuple[NLIPrediction, ...]: ...
