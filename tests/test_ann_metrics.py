import math
import pytest
from eka.evaluation.ann_metrics import recall_at_k, percentile, speedup

@pytest.mark.parametrize("exact,ann,k,expected", [
    ([1,2,3],[1,2,3],3,1),
    ([1,2,3],[4,5,6],3,0),
    ([1,2,3],[1,2],3,2/3),
    ([1,2,3],[3,2,1],3,1),
    ([1,2,3],[4,1,2],2,.5),
    ([1,2,3],[],3,0),
])
def test_recall(exact,ann,k,expected):
    assert recall_at_k(exact,ann,k) == pytest.approx(expected)

@pytest.mark.parametrize("exact,ann,k,error", [
    ([1],[1],True,TypeError), ([1],[1],0,ValueError),
    ([1],[1],2,ValueError), ([1,1],[1,2],2,ValueError),
    ([1,2],[1,1],2,ValueError),
])
def test_recall_invalid(exact,ann,k,error):
    with pytest.raises(error):
        recall_at_k(exact,ann,k)

@pytest.mark.parametrize("p,expected", [(50,30),(95,50),(100,50),(1,10)])
def test_percentile(p,expected):
    values = [50,10,30,20,40]
    assert percentile(values,p) == expected
    assert values == [50,10,30,20,40]

@pytest.mark.parametrize("values,p,error", [
    ([],50,ValueError), ([1],101,ValueError), ([1],0,ValueError),
    ([math.nan],50,ValueError), ([math.inf],50,ValueError),
    ([-1],50,ValueError), ([True],50,TypeError), ([1],True,TypeError),
])
def test_percentile_invalid(values,p,error):
    with pytest.raises(error):
        percentile(values,p)

@pytest.mark.parametrize("a,b,expected", [(100,20,5),(8,16,.5)])
def test_speedup(a,b,expected):
    assert speedup(a,b) == expected

@pytest.mark.parametrize("a,b,error", [
    (100,0,ValueError),(0,10,ValueError),(1,math.inf,ValueError),
    (True,1,TypeError),
])
def test_speedup_invalid(a,b,error):
    with pytest.raises(error):
        speedup(a,b)
