import argparse
import json
from pathlib import Path
from importlib.metadata import version
from eka.infrastructure.aws.bedrock_embedding_provider import BedrockEmbeddingProvider
from scripts.evaluate_embeddings import evaluate, DOCUMENTS, QUERIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='explicitly enable billable inference')
    parser.add_argument('--output', type=Path, default=Path('reports/bedrock_embeddings.json'))
    args = parser.parse_args()
    if not args.run:
        parser.error('use --run to authorize nine billable calls')
    if len(DOCUMENTS)+len(QUERIES) != 9:
        parser.error('unexpected benchmark size')
    if args.output.exists():
        parser.error('report already exists; review it before choosing another output')
    import boto3
    from botocore.config import Config
    session = boto3.Session(profile_name='eka-dev', region_name='us-east-1')
    client = session.client('bedrock-runtime', config=Config(retries={'total_max_attempts': 1}, connect_timeout=5, read_timeout=30))
    provider = BedrockEmbeddingProvider(client)
    try:
        report = evaluate(provider)
    finally:
        print('Usage (reported tokens may omit failed requests):', provider.usage)
    report['usage'] = provider.usage
    report['estimated_cost_usd'] = provider.usage['reported_input_tokens'] * 0.02 / 1000000
    report['assumed_usd_per_million_tokens'] = 0.02
    report['region'] = 'us-east-1'
    report['versions'] = {name: version(name) for name in ('boto3', 'botocore')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
