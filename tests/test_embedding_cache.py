import math
import pytest
from eka.embeddings.embedding_cache import CacheKey, cache_vector, positive_seconds


def test_key_identity():
    key = CacheKey.from_text('a', 'm', 3, 'text')
    assert key == CacheKey.from_text('a', 'm', 3, 'text')
    assert key != CacheKey.from_text('b', 'm', 3, 'text')
    assert key != CacheKey.from_text('a', 'n', 3, 'text')
    assert key != CacheKey.from_text('a', 'm', 4, 'text')
    assert key != CacheKey.from_text('a', 'm', 3, 'text ')
    assert len(key.content_hash) == 64


@pytest.mark.parametrize('text', ['', ' ', None, 1])
def test_bad_text(text):
    with pytest.raises(ValueError):
        CacheKey.from_text('a', 'm', 3, text)


@pytest.mark.parametrize('vector', [[0,0,0], [1,2], [math.nan,0,1], [math.inf,0,1], [1e100,0,1], [1e-100,0,0]])
def test_invalid_vector(vector):
    with pytest.raises(ValueError):
        cache_vector(vector, 3)


def test_boolean_vector():
    with pytest.raises(TypeError):
        cache_vector([True, 0, 1], 3)


def test_float32():
    v = cache_vector([0.1, 0, 1], 3)
    assert v[0] == pytest.approx(0.1)
    assert v == cache_vector(v, 3)


@pytest.mark.parametrize('value', [0, -1, math.inf, math.nan])
def test_invalid_duration(value):
    with pytest.raises(ValueError):
        positive_seconds(value)
