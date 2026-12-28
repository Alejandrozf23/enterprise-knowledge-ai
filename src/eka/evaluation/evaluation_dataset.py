"""Versioned, locally curated evaluation fixture; not a production corpus."""
import hashlib
import json
from pathlib import Path


def load_dataset(path):
    path = Path(path)
    raw = {name: (path/f'{name}.json').read_bytes() for name in ('corpus','queries','qrels')}
    data = {name: json.loads(blob) for name, blob in raw.items()}
    if any(type(d.get('schema_version')) is not int or d['schema_version'] != 2 for d in data.values()):
        raise ValueError('unsupported dataset schema')
    corpus, queries, qrels = data['corpus']['documents'], data['queries']['queries'], data['qrels']['qrels']
    validate_dataset(corpus, queries, qrels)
    return corpus, queries, qrels, {name: hashlib.sha256(blob).hexdigest() for name,blob in raw.items()}


def validate_dataset(corpus, queries, qrels):
    def text(v):
        return isinstance(v,str) and bool(v.strip()) and v == v.strip()
    if not isinstance(corpus,dict) or not corpus or any(not text(k) or not text(v) for k,v in corpus.items()):
        raise ValueError('invalid corpus')
    if not isinstance(queries,list) or not queries or not isinstance(qrels,dict):
        raise ValueError('invalid queries/qrels')
    seen, families = set(), {}
    for row in queries:
        if any(not text(row.get(f)) for f in ('query_id','query','family_id','category','split')):
            raise ValueError('invalid query metadata')
        q, family, split = row['query_id'], row['family_id'], row['split']
        if q in seen or split not in ('dev','validation','test'):
            raise ValueError('duplicate query or invalid split')
        seen.add(q)
        if families.setdefault(family,split) != split:
            raise ValueError('family leakage')
        if type(row.get('answerable')) is not bool:
            raise ValueError('invalid answerability')
        grades = qrels.get(q)
        if not isinstance(grades,dict) or not grades.keys() <= corpus.keys():
            raise ValueError('invalid qrels identity')
        if any(type(g) is not int or not 0 <= g <= 3 for g in grades.values()):
            raise ValueError('invalid grade')
        if row['answerable'] != any(g >= 2 for g in grades.values()):
            raise ValueError('answerability/qrels mismatch')
    if seen != qrels.keys():
        raise ValueError('qrels must match queries')
