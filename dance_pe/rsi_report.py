"""Read-only scoring, trace export and development-only preference proposals."""
import argparse
import copy
import csv
import json
from pathlib import Path
import numpy as np
from . import model
from .rsi_fit import START, decide, rows, score, evaluate, digest, read, dump
from .rsi_skill import measure, BASE


def probes(root):
    sd=root/'skill'
    lock=json.loads((sd/'lock.json').read_text())
    test=json.loads((sd/'test.json').read_text())
    pred=read(sd/'base-test.jsonl')
    inv=copy.deepcopy(pred)
    for r in inv:
        if r['task']=='side':
            v=r['votes'][0]
            v['answer']={'left':'right','right':'left'}.get(v['answer'],v['answer'])
    test['inverted']=measure(inv)
    name=('base' if lock['dev_shadow']==BASE else
          'deployed' if lock['dev_shadow']==lock['skill'] else 'shadow')
    alt=read(sd/(name+'-test.jsonl'))
    # Diagnostic only. Applying a different policy by task was not the original gate.
    combined=[]
    examples=[]
    for r,q in zip(pred,alt,strict=True):
        if (r['sha'],r['f'],r['target'])!=(q['sha'],q['f'],q['target']):
            raise ValueError('Unpaired predictions')
        combined.append(q if r['task']=='side' else r)
        examples.append(dict(n=r['n'],id=r['id'],a=r['f'][0],b=r['f'][1],task=r['task'],
                             target=r['target'],base=r['votes'][0]['answer'],new=q['votes'][0]['answer'],
                             evidence=q['votes'][0]['evidence']))
    test['posthoc_route']=measure(combined)
    counts={}
    for key in ('side','motion'):
        pairs=[(r['target']==r['base'],r['target']==r['new'])for r in examples if r['task']==key]
        counts[key]=dict(fixes=pairs.count((False,True)),regressions=pairs.count((True,False)))
    return dict(lock=lock,test=test,paired=counts,
                repeats={s:[measure(read(sd/('base-'+s+'.jsonl')),j)for j in range(3)]for s in ['dev','cal']}),examples


def preferences(data):
    for r in data:
        if r['split']!='dev' or r['y'] not in ('A','B'):
            continue
        a,b=r['original'],r['candidate']
        yield dict(id=r['id'],video_sha256=r['sha'],f=r['f'],fps=16,topic=r['topic'],
                   chosen=a if r['y']=='A' else b,rejected=b if r['y']=='A' else a,
                   supervision='relative_only',source='assistant_frame_review',
                   review_required=True,train_ready=False)


def publish(root,poses):
    frozen=json.loads((root/'frozen.json').read_text())
    q=frozen['agent']['policy']
    allrows=rows(root,poses,{'dev','cal','test'})
    if digest(model.encode([r for r in allrows if r['split']!='test']))!=frozen['stamp']:
        raise ValueError('Development feedback changed')
    report={}
    for s in ['dev','cal','test','all']:
        data=[r for r in allrows if s=='all' or r['split']==s]
        controls=[evaluate(data,w) for w in frozen['random']]
        table=dict(keep=score(data,lambda r:False),free=score(data,lambda r:True),
                   single=score(data,lambda r:r['votes'][0]=='B'),
                   double=evaluate(data,START),evolved=evaluate(data,q))
        table['random_mean']={k:round(float(np.mean([row[k] for row in controls])),4) for k in controls[0]}
        table['order_agreement']=sum(r['votes'][0]==r['votes'][1]for r in data)
        table['rougeL_input']=round(float(np.mean([r['rouge'] for r in data])),4)
        d=[r for r in data if r['y'] in ('A','B') and r['votes'] in ('AA','BB')]
        table['decided_agreement']=[sum(r['y']==r['votes'][0]for r in d),len(d)]
        report[s]=table
    pref=list(preferences(allrows))
    dump(root/'dev_review_queue.jsonl',pref)
    for r in allrows:
        r['evolved']='B' if decide(r,q)else 'A'
        r['a'],r['b']=r['f']
    detail,examples=probes(root)
    if {r['sha']for r in allrows}&{r['sha']for r in read(root/'skill/jobs.jsonl')}:
        raise ValueError('Overlapping sources')
    usage=[json.loads(f.read_text())['usage']for f in root.rglob('calls/*.json')]
    totals=dict(calls=len(usage),input_tokens=sum(u['prompt_tokens']for u in usage),
                output_tokens=sum(u['completion_tokens']for u in usage))
    results=dict(pairs=report,history=frozen['agent'],skill=detail,usage=totals,dev_queue=len(pref))
    model.save(root/'summary.json',results)
    for name,data in [('edit_review',allrows),('skill_review',examples)]:
        with (root/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    html=Path(__file__).with_name('rsi_review.html').read_text()
    (root/'index.html').write_text(html.replace('PAYLOAD',model.encode([allrows,examples,results]).replace('</','<\\/')))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('poses',type=Path)
    a=p.parse_args()
    print(publish(a.root,a.poses)['usage'])
