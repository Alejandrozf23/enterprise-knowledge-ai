"""Reproduce NLI and annotated answer evaluation without AWS calls."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from eka.context.context_models import Evidence
from eka.evaluation.generative_evaluator import GenerativeEvaluator
from eka.evaluation.generative_gates import generative_gate
from eka.evaluation.generative_metrics import abstention_metrics, binary_metrics, claim_metrics
from eka.evaluation.generative_models import Claim, NLIPair, NLIPrediction, Relation

ROOT = Path(__file__).resolve().parents[1]
REVISION = '8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c'


class FixtureProvider:
    """Oracle for testing metric plumbing only; never a quality baseline."""
    model_id = 'fixture-oracle'

    def __init__(self, labels):
        self.labels = labels

    def predict(self, pairs):
        return tuple(NLIPrediction(*(float(self.labels[p] == r) for r in Relation)) for p in pairs)


def load(name):
    raw = (ROOT/'datasets'/'generative_v1'/name).read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def evaluate(provider, cases, answers):
    pairs = tuple(NLIPair(c['premise'],c['hypothesis']) for c in cases)
    start = perf_counter()
    predictions = provider.predict(pairs)
    elapsed = (perf_counter()-start)*1000
    confusion = Counter((c['expected'],p.relation.value) for c,p in zip(cases,predictions,strict=True))
    tp = sum(c['expected']=='entailment' and p.relation==Relation.ENTAILMENT for c,p in zip(cases,predictions,strict=True))
    fp = sum(c['expected']!='entailment' and p.relation==Relation.ENTAILMENT for c,p in zip(cases,predictions,strict=True))
    fn = sum(c['expected']=='entailment' and p.relation!=Relation.ENTAILMENT for c,p in zip(cases,predictions,strict=True))
    metrics = binary_metrics(tp,fp,fn,len(cases)-tp-fp-fn)
    metrics['multiclass_accuracy'] = sum(confusion[r.value,r.value] for r in Relation)/len(cases)
    rows = [dict(id=c['id'],category=c['category'],expected=c['expected'],predicted=p.relation.value,probabilities=asdict(p)) for c,p in zip(cases,predictions,strict=True)]
    categories = {cat: dict(total=sum(r['category']==cat for r in rows), correct=sum(r['category']==cat and r['expected']==r['predicted'] for r in rows)) for cat in sorted({r['category'] for r in rows})}
    evaluator = GenerativeEvaluator(provider)
    assessments, observations, answer_rows = [], [], []
    for a in answers:
        evidence = tuple(Evidence(e['id'],e['text'],()) for e in a['evidence'])
        claims = tuple(Claim(c['text'],tuple(c['citations'])) for c in a['claims'])
        results = evaluator.evaluate(claims,evidence)
        assessments.extend(results)
        observations.append((a['answerable'],a['answered'],a['correct']))
        answer_rows.append(dict(id=a['id'], metrics=claim_metrics(results), claims=[dict(text=r.claim.text, relation=r.relation.value, valid_citations=r.valid_citations, correct_citations=r.correct_citations, sources={sid:asdict(p) for sid,p in r.sources}) for r in results]))
    return dict(model_id=provider.model_id, nli=dict(metrics=metrics, confusion={a.value:{b.value:confusion[a.value,b.value] for b in Relation} for a in Relation}, categories=categories, results=rows, first_call_ms=elapsed),
                annotated_answers=dict(metrics=claim_metrics(assessments), abstention=abstention_metrics(observations), results=answer_rows),
                illustrative_nli_gate=generative_gate(metrics,minimums={'f1':.90,'multiclass_accuracy':.85},maximums={'fpr':.10}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local',action='store_true',help='Use cached real model instead of fixture oracle')
    parser.add_argument('--revision',default=REVISION)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists(): parser.error('choose a new output path')
    cases, case_digest = load('nli_cases.json')
    answers, answer_digest = load('annotated_answers.json')
    labels = {NLIPair(c['premise'],c['hypothesis']):c['expected'] for c in cases}
    for a in answers:
        for c in a['claims']:
            for e in a['evidence']:
                pair = NLIPair(e['text'],c['text'])
                label = c['relations'][e['id']]
                if pair in labels and labels[pair]!=label: raise ValueError('conflicting fixture labels')
                labels[pair]=label
    if args.local:
        from eka.infrastructure.ml.local_nli_provider import LocalNLIProvider
        provider = LocalNLIProvider(revision=args.revision,batch_size=args.batch_size)
    else:
        provider = FixtureProvider(labels)
    report = evaluate(provider,cases,answers)
    report.update(mode='local_nli' if args.local else 'fixture_oracle', dataset_sha256={'nli':case_digest,'answers':answer_digest}, batch_size=args.batch_size if args.local else None,
                  limitations='Curated development fixtures, annotated claims, independent single-source entailment only. Not live RAG quality, calibrated confidence, or production certification.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    print('NLI:',report['nli']['metrics'])
    print('ANNOTATED ANSWERS:',report['annotated_answers']['metrics'])
    print('ABSTENTION:',report['annotated_answers']['abstention'])
    print('ILLUSTRATIVE GATE:',report['illustrative_nli_gate'])
    print('GENERATIVE EVALUATION COMPLETED:',args.output)
    if not report['illustrative_nli_gate']['passed']: raise SystemExit(1)


if __name__=='__main__': main()
