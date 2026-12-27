"""Offline diagnostic only. Hold back edits that change an explicit image side.
No extra calls. Never writes over the Lite output or its audit trail.
"""
from pathlib import Path
import argparse
import json
import re
from .detail_guard import restrict_flow
from .model import encode
from .vision import sentence


def sides(t):
    return re.findall(r'\bscreen[-‐‑– ](left|right)\b',t.lower())


def candidate(row, audit, english):
    if row.get('pe')!='lite-1':
        raise ValueError('Need lite-1')
    result=[]
    for event,record,proposed in zip(row['events'],audit,english,strict=True):
        if record['f']!=event['f'] or restrict_flow(record['checked'],proposed)!=event['text']:
            raise ValueError('Inconsistent audit or surface text')
        item=event.copy()
        if record['accepted'] and sides(record['text'])!=sides(record['checked']):
            item.update(text=sentence(record['text']),correction=False,side_held_back=True,
                        flags=list(event['flags'])+['review original side'])
        result.append(item)
    return dict(row,pe='lite-1-side-diagnostic',events=result,
                caption=' '.join(e['text']for e in result if e['include_in_caption']),
                qc=dict(row['qc'],flagged_intervals=sum(bool(e['flags'])for e in result),
                        side_held_back=sum(bool(e.get('side_held_back'))for e in result)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    files=sorted((args.run/'data').glob('*/final.json'))
    if not files:
        parser.error('No completed Lite cases')
    with args.out.open('x',encoding='utf8')as dest:
        for file in files:
            def read(p):
                return json.loads(file.with_name(p).read_text(encoding='utf8'))
            result=candidate(read('final.json'),read('lite_audit.json'),read('english.json'))
            result.pop('signature',None)
            print(encode(result),file=dest)

if __name__=='__main__':
    main()
