from decimal import Decimal
import pytest
from eka.generation.generation_cost import TokenPricing
from eka.generation.generation_models import TokenUsage

def test_cost():
    assert TokenPricing(Decimal('.035'), Decimal('.14')).estimate(TokenUsage(180, 25, 205)) == Decimal('.0000098')

@pytest.mark.parametrize('price', ['NaN', 'Infinity', '-1'])
def test_invalid_price(price):
    with pytest.raises(ValueError):
        TokenPricing(Decimal(price), Decimal('0'))

def test_no_float_price():
    with pytest.raises(TypeError):
        TokenPricing(.035, Decimal('.14'))
