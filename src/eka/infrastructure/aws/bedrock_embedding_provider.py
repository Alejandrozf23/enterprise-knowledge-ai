import json
from time import perf_counter
from eka.embeddings.vector_math import validate_vector, l2_norm

MODEL_ID = 'amazon.titan-embed-text-v2:0'


class BedrockEmbeddingProvider:
    def __init__(self, client, *, dimensions=512, max_requests=9):
        if type(dimensions) is not int or dimensions not in (256, 512, 1024):
            raise ValueError('unsupported Titan dimensions')
        if type(max_requests) is not int or max_requests <= 0:
            raise ValueError('invalid request budget')
        self._client = client
        self._dimensions = dimensions
        self._max_requests = max_requests
        self._requests = 0
        self._tokens = 0
        self._latencies = []

    @property
    def dimensions(self):
        return self._dimensions

    @property
    def model_id(self):
        return f'bedrock/{MODEL_ID}:l2:float:{self.dimensions}'

    @property
    def usage(self):
        return {'requests_attempted': self._requests, 'reported_input_tokens': self._tokens,
                'successful_responses': len(self._latencies),
                'latency_ms': list(self._latencies)}

    def embed(self, texts):
        if isinstance(texts, (str, bytes)):
            raise TypeError('expected a sequence of texts')
        texts = list(texts)
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError('text must be a nonempty string')
            if len(text) > 50000:
                raise ValueError('text exceeds Titan character limit')
        if self._requests + len(texts) > self._max_requests:
            raise RuntimeError('request budget exceeded')
        vectors = []
        for text in texts:
            self._requests += 1
            start = perf_counter()
            response = self._client.invoke_model(
                modelId=MODEL_ID, contentType='application/json', accept='application/json',
                body=json.dumps({'inputText': text, 'dimensions': self.dimensions, 'normalize': True}))
            with response['body'] as stream:
                result = json.load(stream)
            tokens = result.get('inputTextTokenCount')
            if type(tokens) is not int or tokens < 0:
                raise ValueError('invalid token count')
            self._tokens += tokens
            self._latencies.append((perf_counter() - start)*1000)
            vector = validate_vector(result['embedding'])
            if len(vector) != self.dimensions or abs(l2_norm(vector)-1) > 1e-3:
                raise ValueError('invalid normalized embedding')
            vectors.append(list(vector))
        return vectors
