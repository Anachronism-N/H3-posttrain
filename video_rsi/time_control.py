"""Timestamp specificity: text-only predicate selection, then pose agreement vs 1s shift."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np


def predicates(text):
    """Restricted English grammar. Never use pose or a score to select a clause."""
    t=text.lower()
    if re.search(r'\b(then|alternat\w*|twice|repeatedly)\b',t):return []
    if re.match(r'(raise|lift|drop|lower) (?:the |your )?(?:both )?(arms|hands|wrists|fists)\b',t):
        return [('direction',1 if t.startswith(('raise','lift')) else -1)]
    matches=re.findall(r'screen-(left|right) (?:hand|arm|fist|wrist)\b[^.,;]{0,40}?'
                       r'\b(?:overhead|above (?:the |your )?head|(?:at|to|beside|near) (?:the |your )?'
                       r'(?:forehead|temple|head|chin|cheek|face))\b',t)
    if len(matches)==1 and not re.search(r'from (?:the |your )?(?:head|overhead|face|above)|both (?:hands|arms)',t):
        return [('side',1 if matches[0]=='left' else -1)]
    return []


def measure(xy,valid,score,a,b,kind):
    ok=valid[a:b+1].astype(bool)&(score[a:b+1]>=.35)
    pts=xy[a:b+1]
    if not ok[:,[2,4,5,7,8,11]].all() or not np.isfinite(pts[:,[2,4,5,7,8,11]]).all():return None
    scale=np.median(np.linalg.norm((pts[:,2]+pts[:,5]-pts[:,8]-pts[:,11])/2,axis=1))
    if scale<80:return None
    h=(pts[:,[2,5],1]-pts[:,[4,7],1])/scale
    if kind=='side':
        gap=pts[:,5,0]-pts[:,2,0]
        if abs(gap[-1])<.26*scale:return None
        return float(np.sign(gap[-1])*(pts[-1,7,1]-pts[-1,4,1])/scale)
    delta=h[-1]-h[0]
    return float(max(delta.min(),0)+min(delta.max(),0))


def compute(out,captions,poses):
    skip={r['id']for r in json.loads((out/'pairs.json').read_text())}
    pool=[]
    for r in map(json.loads,captions.read_text().splitlines()):
        if r['id']in skip:continue
        path=poses/(r['id']+'.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['pose_sha256']:raise ValueError('bad pose')
        with np.load(path) as p:args=p['xy'],p['valid'],p['score']
        for e in r['events']:
            a,b=e['f']
            if b-a<2 or b-a>14 or e['flags']:continue
            for kind,sign in predicates(e['text']):
                shifts=[x for x in [-16,16] if 0<=a+x and b+x<=80]
                if not shifts:continue
                shift=shifts[int(hashlib.sha256(f"{r['id']}:{a}".encode()).hexdigest(),16)%len(shifts)]
                values=[measure(*args,a+x,b+x,kind) for x in (0,shift)]
                pool.append(dict(case=r['case'],kind=kind,start=a,end=b,shift=shift,text=e['text'],
                                 expected=sign,aligned=values[0],shifted=values[1]))
    with (out/'time_control.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=pool[0])
        w.writeheader()
        w.writerows(pool)
    results=[]
    for kind,margin in [('side',.22),('direction',.12)]:
        group=[x for x in pool if x['kind']==kind]
        valid=[x for x in group if x['aligned'] is not None and x['shifted'] is not None]
        for factor in [.5,1,1.5]:
            by_case={}
            for x in valid:
                values=[int(x[k]*x['expected']>margin*factor) for k in ('aligned','shifted')]
                by_case.setdefault(x['case'],[]).append(values)
            if not by_case:continue
            pairs=np.array([np.mean(values,axis=0)for values in by_case.values()])
            d=pairs[:,0]-pairs[:,1]
            rng=np.random.default_rng(2817)
            bootstrap=rng.choice(d,(5000,len(d))).mean(axis=1)
            results.append(dict(kind=kind,margin=round(factor*margin,3),candidates=len(group),
                            valid=len(valid),clips=len(pairs),aligned=pairs[:,0].mean(),shift=pairs[:,1].mean(),
                            difference=d.mean(),ci95=np.quantile(bootstrap,[.025,.975]).tolist()))
    (out/'timing.json').write_text(json.dumps(results,indent=2))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for field in ['out','captions','poses']:p.add_argument(field,type=Path)
    args=p.parse_args()
    for item in compute(**vars(args)):print(item)
