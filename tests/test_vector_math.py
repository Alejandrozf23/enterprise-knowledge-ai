import math
import pytest
from eka.embeddings.vector_math import dot_product, l2_norm, normalize_vector, cosine_similarity


def test_dot():
    assert dot_product([1,2], (3,4)) == 11


def test_norm():
    assert l2_norm([3,4]) == 5
    assert l2_norm([0,0]) == 0


def test_normalize():
    source = [3,4]
    assert normalize_vector(source) == pytest.approx([.6,.8])
    assert source == [3,4]


@pytest.mark.parametrize('a,b,expected', [([1,0],[0,1],0),([1,2],[2,4],1),([2,0],[-5,0],-1)])
def test_cosine(a,b,expected):
    assert cosine_similarity(a,b) == pytest.approx(expected)


@pytest.mark.parametrize('vector,error', [([],ValueError),([True],TypeError),(['1'],TypeError),([math.nan],ValueError),([math.inf],ValueError),([10**400],ValueError),('123',TypeError)])
def test_invalid(vector,error):
    with pytest.raises(error): l2_norm(vector)


@pytest.mark.parametrize('operation',[dot_product,cosine_similarity])
def test_dimension_mismatch(operation):
    with pytest.raises(ValueError): operation([1],[1,2])


def test_zero():
    with pytest.raises(ValueError): normalize_vector([0])
    with pytest.raises(ValueError): cosine_similarity([0],[1])


def test_extremes():
    assert normalize_vector([1e308,1e308]) == pytest.approx([2**-.5]*2)
    with pytest.raises(ValueError): dot_product([1e308],[1e308])
    with pytest.raises(ValueError): l2_norm([1.7e308,1.7e308])
