import pytest
from eka.context.token_budget import TokenBudget


def test_reservations():
    assert TokenBudget(16384,900,184,3000,600,2000,500).available == 9200
    assert TokenBudget(10, output=10).available == 0


@pytest.mark.parametrize('kwargs', [{'window':0}, {'window':10,'output':11}, {'window':True}, {'window':10,'history':-1}, {'window':10,'query':False}])
def test_invalid(kwargs):
    with pytest.raises((ValueError, TypeError)):
        TokenBudget(**kwargs)
