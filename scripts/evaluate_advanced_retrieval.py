"""Compare existing retrievers on a versioned, family-split fixture."""
import argparse
import json
import math
import platform
import subprocess
from getpass import getpass
from pathlib import Path
from statistics import mean
from time import perf_counter

from eka.evaluation.advanced_metrics import ranking_metrics, answerability_metrics
from eka.evaluation.evaluation_dataset import load_dataset
from eka.evaluation.paired_evaluation import compare
from eka.evaluation.pareto import pareto_frontier
from eka.evaluation.regression_gates import quality_gate
from eka.retrieval.lexical_ranking import RankedLexicalIndex

ROOT = Path(__file__).resolve().parents[1]
K = 5
DEPTH = 10


def summarize(rows):
    answerable = [r for r in rows if r['metrics'] is not None]
    times = sorted(r['latency_ms'] for r in rows)
    quality = ({key: mean(r['metrics'][key] for r in answerable)
                for key in answerable[0]['metrics']} if answerable else {})
    if quality:
        quality['map'] = quality.pop('ap')
    return dict(query_count=len(rows), answerable_count=len(answerable),
                **quality, latency_p95_ms=times[math.ceil(.95*len(times))-1])


def evaluate(corpus, queries, qrels, *, live=None, threshold=None):
    """Live callback returns {name: (ordered labels, elapsed ms, top logit or None)}."""
    index = RankedLexicalIndex(corpus)
    experiments = {}
    for q in queries:
        text, qid = q['query'], q['query_id']
        start = perf_counter()
        hits = index.search_bm25(text, top_k=K)
        results = {'bm25': ([h.document_id for h in hits], (perf_counter()-start)*1000, None)}
        if live is not None:
            results.update(live(text))
        for name,(ids,ms,score) in results.items():
            if len(ids)>K or len(ids)!=len(set(ids)) or not set(ids)<=corpus.keys():
                raise ValueError('invalid retrieved identities')
            if not math.isfinite(ms) or ms<0 or (score is not None and not math.isfinite(score)):
                raise ValueError('invalid measurement')
            grades = qrels[qid]
            metrics = ranking_metrics(ids,grades,K) if q['answerable'] else None
            row = dict(query_id=qid, family_id=q['family_id'], category=q['category'],
                       answerable=q['answerable'], ranking=ids, metrics=metrics,
                       latency_ms=ms, top_logit=score,
                       judged_fraction=sum(d in grades for d in ids)/len(ids) if ids else None,
                       missed_relevant=sorted(d for d,g in grades.items() if g>=2 and d not in ids),
                       explicit_negatives=[d for d in ids if grades.get(d)==0])
            experiments.setdefault(name,[]).append(row)
    result = {name:dict(overall=summarize(rows), results=rows,
                    by_category={c:summarize([r for r in rows if r['category']==c])
                                 for c in sorted({r['category'] for r in rows})})
              for name,rows in experiments.items()}
    if threshold is not None and 'cross_encoder' in experiments:
        rows = experiments['cross_encoder']
        result['cross_encoder']['answerability'] = answerability_metrics(
            {r['query_id']:r['answerable'] for r in rows},
            {r['query_id']:r['top_logit'] is not None and r['top_logit']>=threshold for r in rows})
    return result


def compare_experiments(experiments):
    comparisons = {}
    for base, candidate in [('bm25','dense_exact'),('fts','hybrid_rrf'),('dense_exact','hybrid_rrf'),('hybrid_rrf','cross_encoder')]:
        if base not in experiments or candidate not in experiments:
            continue
        a,b=experiments[base],experiments[candidate]
        families={r['query_id']:r['family_id'] for r in a['results'] if r['answerable']}
        if not families:
            continue
        def scores(experiment,metric):
            return {r['query_id']:r['metrics'][metric] for r in experiment['results'] if r['answerable']}
        item={metric:compare(scores(a,metric),scores(b,metric),families=families)
              for metric in ('recall','mrr','ap','ndcg')}
        item['illustrative_quality_gate']=quality_gate(a['overall'],b['overall'],{'recall':.01,'mrr':.02,'ndcg':.02})
        item['identifier_gate']=quality_gate(a['by_category']['identifier'],b['by_category']['identifier'],{'recall':0}) if 'recall' in a['by_category'].get('identifier',{}) else None
        comparisons[f'{base}_vs_{candidate}']=item
    return comparisons


def live_engine(corpus, revision, reranker_revision, stack):
    from scripts.evaluate_hybrid_retrieval import build_benchmark_fixture
    from eka.infrastructure.postgres.database_config import connect_database
    from eka.infrastructure.postgres.postgres_document_repository import PostgresDocumentRepository
    from eka.infrastructure.postgres.postgres_embedding_repository import PostgresEmbeddingRepository
    from eka.infrastructure.postgres.postgres_lexical_repository import PostgresLexicalRepository
    from eka.infrastructure.ml.local_embedding_provider import LocalEmbeddingProvider
    from eka.infrastructure.ml.local_reranker_provider import LocalRerankerProvider
    from eka.embeddings.document_embedding import embed_artifact
    from eka.embeddings.embedding_repository import ModelSpec
    from eka.retrieval.retrieval_adapters import DenseRetrieverAdapter, LexicalRetrieverAdapter
    from eka.retrieval.hybrid_retriever import HybridRetriever
    from eka.reranking.reranking_retriever import RerankingRetriever
    password=getpass('PostgreSQL eka_app password: ')
    def connect(): return connect_database(password=password)
    artifact,catalog,labels=build_benchmark_fixture(corpus,prefix='p105')
    embedder=LocalEmbeddingProvider(revision=revision,local_files_only=True)
    reranker=LocalRerankerProvider(revision=reranker_revision,batch_size=4,max_length=512,local_files_only=True)
    model=ModelSpec(embedder.model_id,'local',embedder.dimensions,True)
    repo=PostgresEmbeddingRepository(connect)
    PostgresDocumentRepository(connect).save_artifact(artifact)
    records=embed_artifact(artifact,embedder,batch_size=8)
    if len(records)!=len(catalog) or {r.chunk_id for r in records}!=set(catalog):
        raise RuntimeError('embedding coverage mismatch')
    repo.save(model,records)
    conn=stack.enter_context(connect())
    conn.autocommit=True
    role,version=conn.execute("SELECT current_user, (SELECT extversion FROM pg_extension WHERE extname='vector')").fetchone()
    if role!='eka_app' or version is None: raise RuntimeError('expected application role and pgvector')
    fts=LexicalRetrieverAdapter.from_postgres_fts(PostgresLexicalRepository(conn),catalog)
    dense=DenseRetrieverAdapter(embedder,repo,model,catalog)
    hybrid=HybridRetriever({'fts':fts,'dense':dense},candidate_k=DEPTH)
    engine=RerankingRetriever(hybrid,reranker,candidate_k=DEPTH)
    def run(query):
        results={}
        for name,adapter in [('fts',fts),('dense_exact',dense)]:
            start=perf_counter(); hits=adapter.search(query,top_k=K)
            results[name]=([labels[h.chunk_id] for h in hits],(perf_counter()-start)*1000,None)
        start=perf_counter(); pool=hybrid.search(query,top_k=DEPTH); elapsed=(perf_counter()-start)*1000
        results['hybrid_rrf']=([labels[h.chunk_id] for h in pool[:K]],elapsed,None)
        start=perf_counter(); ranked=engine.rerank(query,pool,top_k=K); extra=(perf_counter()-start)*1000
        results['cross_encoder']=([labels[h.chunk_id] for h in ranked],elapsed+extra,ranked[0].reranker_score if ranked else None)
        return results
    run('AWS documentation')  # warm-up outside measurement
    return run,dict(embedding_model_id=model.model_id,reranker_model_id=reranker.model_id,pgvector_extension=version,role=role,device='cpu',batch_size=4,max_length=512)


def main():
    from contextlib import ExitStack
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['dev','validation','test'],required=True)
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--revision'); parser.add_argument('--reranker-revision')
    parser.add_argument('--threshold',type=float,help='Explicit experimental logit threshold; freeze before test')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error('output already exists; choose a new path')
    if args.live and not (args.revision and args.reranker_revision): parser.error('live requires both revisions')
    if args.threshold is not None and (not args.live or not math.isfinite(args.threshold)): parser.error('finite threshold requires live')
    corpus,queries,qrels,digests=load_dataset(ROOT/'datasets/retrieval_v2')
    queries=[q for q in queries if q['split']==args.split]
    with ExitStack() as stack:
        live,metadata=live_engine(corpus,args.revision,args.reranker_revision,stack) if args.live else (None,{})
        experiments=evaluate(corpus,queries,qrels,live=live,threshold=args.threshold)
    report=dict(schema_version=1,dataset_id='aws-retrieval-v2',split=args.split,digests=digests,
                git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                git_dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),
                python=platform.python_version(),platform=platform.platform(),
                document_count=len(corpus),query_count=len(queries),top_k=K,candidate_k=DEPTH,
                relevance_threshold=2,ap_denominator='total_relevant',ndcg_gain='exponential',
                answerability_threshold=args.threshold,configuration=metadata,
                limitations='Synthetic curated fixture, sparse judgments (unjudged treated as zero), small family count; sequential local timing, not SLA; no ACL or production security assessment.',
                experiments=experiments,comparisons=compare_experiments(experiments),
                pareto=pareto_frontier([dict(id=name,quality=exp['overall']['ndcg'],latency_ms=exp['overall']['latency_p95_ms']) for name,exp in experiments.items() if 'ndcg' in exp['overall']]))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as f: json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')
    for name,exp in experiments.items(): print(name,json.dumps(exp['overall']))
    print('ADVANCED RETRIEVAL EVALUATION COMPLETED:',args.output)


if __name__=='__main__': main()
