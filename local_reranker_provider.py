import math
import re

from collections.abc import Sequence


MODEL_NAME = "BAAI/bge-reranker-v2-m3"


class LocalRerankerProvider:

    def __init__(
        self,
        *,
        revision,
        batch_size=8,
        max_length=512,
        local_files_only=True,
        model_factory=None,
    ):
        if not isinstance(revision, str) or not re.fullmatch(
            r"[0-9a-f]{40}", revision
        ):
            raise ValueError("revision must be a full SHA")

        for name, value in (
            ("batch_size", batch_size),
            ("max_length", max_length),
        ):
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")

            if value <= 0:
                raise ValueError(f"{name} must be positive")

        if model_factory is None:
            from sentence_transformers import CrossEncoder

            model_factory = CrossEncoder

        self._model = model_factory(
            MODEL_NAME,
            revision=revision,
            device="cpu",
            max_length=max_length,
            trust_remote_code=False,
            local_files_only=local_files_only,
        )

        self._batch_size = batch_size
        self._max_length = max_length

        self._model_id = (
            f"{MODEL_NAME}@{revision}"
            f":logits:max{max_length}"
        )

    @property
    def model_id(self):
        return self._model_id

    def score(self, query, documents):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be nonempty")

        if isinstance(documents, (str, bytes)) or not isinstance(
            documents, Sequence
        ):
            raise TypeError("documents must be a sequence")

        pairs = []

        for document in documents:
            if not isinstance(document, str):
                raise TypeError("document must be a string")

            if not document.strip():
                raise ValueError("document must not be empty")

            tokens = self._model.tokenizer(
                query,
                document,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]

            if len(tokens) > self._max_length:
                raise ValueError(
                    "query-document pair exceeds token limit"
                )

            pairs.append((query, document))

        if not pairs:
            return []

        from torch.nn import Identity

        raw = self._model.predict(
            pairs,
            batch_size=self._batch_size,
            activation_fn=Identity(),
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        rows = raw.tolist()

        if not isinstance(rows, list):
            raise ValueError("invalid score output")

        if len(rows) != len(pairs):
            raise ValueError("score count mismatch")

        result = []

        for score in rows:
            if isinstance(score, bool) or not isinstance(
                score, (int, float)
            ):
                raise TypeError("invalid score type")

            score = float(score)

            if not math.isfinite(score):
                raise ValueError("nonfinite score")

            result.append(score)

        return result