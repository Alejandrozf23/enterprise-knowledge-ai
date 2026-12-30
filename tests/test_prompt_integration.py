from pathlib import Path
from eka.context.context_assembler import ContextAssembler
from eka.context.token_counter import WordCounter
from eka.prompting.prompt_builder import PromptBuilder
from eka.prompting.response_contract import validate_generated_answer
from eka.retrieval.retrieval_models import ChunkMetadata


def test_context_to_contract():
    bundle = ContextAssembler(WordCounter()).assemble([ChunkMetadata('D04','doc','Uploading requires s3:PutObject.')],token_budget=24)
    request = PromptBuilder(WordCounter(),counter_id='proxy').build('Which permission?',bundle,context_window=512,reserved_output_tokens=64)
    answer = validate_generated_answer('{"status":"ANSWERED","answer":"s3:PutObject","citations":["S1"]}',request.allowed_sources)
    assert dict(request.provenance)[answer.citations[0]][0].chunk_id == 'D04'
