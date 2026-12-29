from eka.context.context_assembler import ContextAssembler
from eka.context.token_counter import WordCounter
from eka.evaluation.context_metrics import context_metrics
from eka.retrieval.retrieval_models import ChunkMetadata


def test_coverage():
    bundle = ContextAssembler(WordCounter()).assemble([ChunkMetadata('A','D','text'), ChunkMetadata('B','E','text')], token_budget=100)
    m = context_metrics(bundle, {'B','C'}, {'A','B'})
    assert m['context_precision'] == 1
    assert m['context_recall'] == .5
    assert m['evidence_retention'] == 1
    assert m['duplicate_rate'] == .5
    assert not m['budget_overflow']
    assert context_metrics(bundle,set(),{'A','B'})['context_recall'] is None
