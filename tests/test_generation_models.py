import pytest
from eka.generation.generation_models import GenerationConfig, TokenUsage

@pytest.mark.parametrize('args', [(True, 1, 2), (1, False, 1), (1, 2, True), (1.0, 1, 2)])
def test_usage_types(args):
    with pytest.raises(TypeError):
        TokenUsage(*args)

@pytest.mark.parametrize('args', [(-1, 2, 1), (1, 2, 4), (1, -1, 0)])
def test_usage_values(args):
    with pytest.raises(ValueError):
        TokenUsage(*args)

@pytest.mark.parametrize('kwargs', [{'max_output_tokens': 0}, {'temperature': float('nan')}, {'temperature': 1.1}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        GenerationConfig(**kwargs)

@pytest.mark.parametrize('kwargs', [{'max_output_tokens': True}, {'temperature': False}, {'temperature': '0'}])
def test_config_types(kwargs):
    with pytest.raises(TypeError):
        GenerationConfig(**kwargs)

def test_valid_usage():
    assert TokenUsage(180, 25, 205).total_tokens == 205
