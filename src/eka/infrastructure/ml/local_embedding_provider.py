import re
from collections.abc import Sequence
from eka.embeddings.vector_math import validate_vector, l2_norm

MODEL_NAME = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'


class LocalEmbeddingProvider:
    def __init__(self, *, revision, batch_size=32, local_files_only=False, model_factory=None):
        if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError('revision must be a full model commit SHA')
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError('batch_size must be positive')
        if model_factory is None:
            from sentence_transformers import SentenceTransformer
            model_factory = SentenceTransformer
        self._model = model_factory(MODEL_NAME, revision=revision, device='cpu',
                                    trust_remote_code=False, local_files_only=local_files_only)
        dimension_fn = getattr(self._model, 'get_embedding_dimension', None)
        if dimension_fn is None:
            dimension_fn = self._model.get_sentence_embedding_dimension
        self._dimensions = dimension_fn()
        self._limit = self._model.max_seq_length
        if type(self._dimensions) is not int or self._dimensions != 384:
            raise ValueError('unexpected model dimensions')
        if type(self._limit) is not int or self._limit <= 0:
            raise ValueError('invalid model sequence limit')
        self._model_id = f'{MODEL_NAME}@{revision}:l2:float32:max{self._limit}'
        self._batch_size = batch_size

    @property
    def model_id(self):
        return self._model_id

    @property
    def dimensions(self):
        return self._dimensions

    @property
    def max_seq_length(self):
        return self._limit

    def token_count(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('text must be a nonempty string')
        return len(self._model.tokenizer(text, add_special_tokens=True,
                                         truncation=False)['input_ids'])

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError('texts must be a sequence of strings')
        texts = list(texts)
        for index, text in enumerate(texts):
            count = self.token_count(text)
            if count > self._limit:
                raise ValueError(f'text {index} has {count} tokens; limit is {self._limit}')
        if not texts:
            return []
        raw = self._model.encode(texts, batch_size=self._batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False, precision='float32')
        rows = raw.tolist()
        if len(rows) != len(texts):
            raise ValueError('wrong vector count')
        result = []
        for row in rows:
            vector = validate_vector(row)
            if len(vector) != self.dimensions:
                raise ValueError('dimension mismatch')
            if abs(l2_norm(vector) - 1.0) > 1e-5:
                raise ValueError('expected unit vector')
            result.append(list(vector))
        return result
