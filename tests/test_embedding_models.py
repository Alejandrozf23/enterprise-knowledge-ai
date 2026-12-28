from dataclasses import FrozenInstanceError
import pytest
from eka.embeddings.embedding_models import EmbeddingRecord


def test_record_immutable():
    values = [1,2]
    record = EmbeddingRecord('d','c','fake-v1',2,values)
    values[0] = 9
    assert record.embedding == (1.,2.)
    with pytest.raises(FrozenInstanceError): record.model_id = 'other'
    output = record.to_dict()
    output['embedding'][0] = 10
    assert record.embedding[0] == 1


@pytest.mark.parametrize('dimensions,vector', [(3,[1,2]),(True,[1]),(2,[0,0]),(2,[1,float('nan')])])
def test_invalid_record(dimensions,vector):
    with pytest.raises(ValueError): EmbeddingRecord('d','c','m',dimensions,vector)
