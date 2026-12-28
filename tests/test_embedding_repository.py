import pytest
from eka.embeddings.embedding_repository import ModelSpec, float32_vector, validate_top_k


@pytest.mark.parametrize('value', [True, 1.0, '3'])
def test_top_k_type(value):
    with pytest.raises(TypeError):
        validate_top_k(value)


@pytest.mark.parametrize('value', [0, 101])
def test_top_k_range(value):
    with pytest.raises(ValueError):
        validate_top_k(value)


def test_float32_rounding():
    assert float32_vector([0.6, 0.8], 2) == pytest.approx((0.6, 0.8))


@pytest.mark.parametrize('values', [[0, 0], [1e-100, 0], [1e100, 0], [float('nan'), 1], [1]])
def test_invalid_vector(values):
    with pytest.raises(ValueError):
        float32_vector(values, 2)


def test_model_normalization():
    model = ModelSpec('m', 'local', 2, True)
    assert model.vector([1, 0]) == (1.0, 0.0)
    with pytest.raises(ValueError):
        model.vector([2, 0])


def test_model_metadata():
    with pytest.raises(ValueError):
        ModelSpec('m', 'local', True, True)
