"""Bounded updates to an edit acceptance policy. No captioner training or test feedback."""
import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path
import numpy as np
from . import model, phases, grounding
from .rsi_trial import read, dump, digest, options

NAMES=['bias','votes','pose','side_change','hold_change','new_detail','lost_detail','unstable']
# score > 0 commits a change. Baseline requires both VLM votes.
START=[-3,2,0,0,0,0,0,0]
ATTR=re.compile(r'\b(?:arm|hand|fist|foot|feet|leg|knee|elbow|head|hips?|torso|toe|heel|wrist|shoulder|fan)s?\b',re.I)


def rouge_l(a,b):
    """Token LCS F1 relative to the input, only a drift diagnostic."""
    a,b=[re.findall(r'[a-z0-9]+',s.lower())for s in (a,b)]
    row=[0]*(len(b)+1)
    for x in a:
        prev=row
        row=[0]
        for j,y in enumerate(b):
            row.append(prev[j]+1 if x==y else max(prev[j+1],row[-1]))
    return 2*row[-1]/max(1,len(a)+len(b))


def alignment(text,info):
    # Limited to literal, unambiguous arm predicates. No anatomy inferred from wrist X.
    if re.search(r'\b(?:then|again|twice)\b',text,re.I):
        return 0
    score=0
    for m in grounding.ARM.finditer(text):
        arm=info['arms'].get(m[2].lower())
        if not arm:
            continue
        path=arm['vertical']
        sign='up' if m[1].lower().startswith(('rai','li')) else 'down'
        if path in (['up'],['down']):
            score+=1 if path[0]==sign else -1
        elif path==['level']:
            score-=1
    for m in re.finditer(r'\b(?:hold|keep) (?:the )?screen-(left|right) (?:arm|hand|fist|wrist)\b',text,re.I):
        path=info['arms'].get(m[1].lower(),{}).get('vertical')
        if path==['level']:
            score+=1
    return score


def features(r,xy,votes):
    a,b=options(r,False)
    info=phases.evidence(xy,r['f'])
    net=sum({'A':-1,'B':1,'T':0,'U':0}[v] for v in votes)
    attrs=lambda t:set(ATTR.findall(t.lower()))
    has_hold=lambda t:bool(re.search(r'\b(keep|hold|maintain|stay|remain)\w*\b',t,re.I))
    return [1,net,int(np.sign(alignment(b,info)-alignment(a,info))),
            int(phases.subjects(a)!=phases.subjects(b)),int(has_hold(b) and not has_hold(a)),
            int(bool(phases.digits(b)-phases.digits(a) or attrs(b)-attrs(a))),
            int(bool(attrs(a)-attrs(b))),int(len(info['arms'])<2)]


def rows(root,poses,splits):
    pool=read(root/'pool.jsonl')
    notes={}
    for s in (root/'ratings.tsv').read_text().splitlines():
        n,y,topic,note=s.split(maxsplit=3)
        if y not in ('A','B','T','U') or int(n) in notes:
            raise ValueError('Invalid rating')
        notes[int(n)]=y,topic,note
    out=[]
    if len({r['sha'] for r in pool})!=len(pool):
        raise ValueError('Duplicate video')
    for r in pool:
        if r['split'] not in splits:
            continue
        y,topic,note=notes[r['n']]
        if r['flip'] and y in ('A','B'):
            y='B' if y=='A' else 'A'
        v=json.loads((root/r['id']/'votes.json').read_text())
        if v['f']!=r['f'] or v['input_sha']!=digest(model.encode(options(r,False))):
            raise ValueError('Stale votes')
        votes=''.join(t['canonical'] for t in v['votes'])
        path=poses/(r['id']+'.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['pose_sha']:
            raise ValueError('Pose mismatch')
        with np.load(path,allow_pickle=False)as p:
            xy=p['xy'].astype(float)
            xy[~p['valid'].astype(bool)|(p['score']<.35)]=np.nan
        out.append(dict(**r,y=y,topic=topic,note=note,votes=votes,x=features(r,xy,votes),
                        rouge=rouge_l(*options(r,False))))
    return out


def decide(r,w):
    return sum(i*j for i,j in zip(r['x'],w,strict=True))>0


def score(data,select):
    chosen=[r for r in data if select(r)]
    c=collections.Counter(r['y']for r in chosen)
    all_c=collections.Counter(r['y']for r in data)
    win,loss,unclear=c['B'],c['A'],c['U']+c['T']
    return dict(n=len(data),edits=len(chosen),wins=win,harm=loss,unclear=unclear,
                utility=win-1.5*loss-.25*unclear,correct=win+all_c['A']-loss,
                decisive=all_c['A']+all_c['B'],available=all_c['B'])


def evaluate(data,w):
    return score(data,lambda r:decide(r,w))


def ask(dev,parent,history,root,g):
    q="""Improve the policy for accepting an English dance caption correction. Every example is a
different video. Return JSON {"policies":[four different arrays of eight integers each],
"step":2,"guidance":"short search rationale"}. Each integer is in [-6,6]. Step is 1,2 or 3.
A positive dot product accepts. Features are bias=1, net votes for correction (-2..2),
signed change in measured vertical wrist agreement (-1,0,1), changed limb references,
new hold wording, new detail, dropped detail, unreliable tracking (last five are binary).
Do not reward side swaps or deleting actions by default. In dev tuples the final column
is gain for accepting: 1 improved, -1.5 regression, -0.25 tie or unclear. Aim for highest
sum while avoiding harm. Suggest diverse robust rules, and adjust mutation step for the next
generation. Never emit executable code. Here are development rows only.\n"""
    payload=dict(data=[r['x']+[{'A':-1.5,'B':1}.get(r['y'],-.25)]for r in dev],
                 parent=parent,history=history)
    def validate(v):
        ps=v['policies']
        if (not isinstance(ps,list) or len(ps)!=4 or any(not isinstance(w,list) or len(w)!=8 or
                any(type(x)!=int or abs(x)>6 for x in w) for w in ps) or
                v['step'] not in (1,2,3) or not isinstance(v['guidance'],str)):
            raise ValueError('Require 4 arrays of 8 bounded integers, step 1..3, and guidance')
        return v
    return model.ask(root/'optimizer',f'g{g}',q+model.encode(payload),validate=validate)


def search(dev,cal,root,agent,seed=91):
    if not dev or not cal or any(r['split']!='dev'for r in dev) or any(r['split']!='cal'for r in cal):
        raise ValueError('Expected development and calibration only')
    rng=random.Random(seed)
    parent=START[:]
    step=2
    history=[]
    for g in range(4):
        if agent:
            ans=ask(dev,parent,history,root,g)
            pool=ans['policies'][:]
        else:
            pool=[[rng.randint(-6,6) for _ in parent]for _ in range(4)]
        for _ in range(8):
            pool.append([max(-6,min(6,v+rng.randint(-step,step))) if rng.random()<.55 else v for v in parent])
        rates=[evaluate(dev,w) for w in pool]
        idx=max(range(len(pool)),key=lambda i:(rates[i]['utility'],-rates[i]['harm'],-rates[i]['edits']))
        best=pool[idx]
        def better(dataset):
            now,prev=evaluate(dataset,best),evaluate(dataset,parent)
            return now['utility']>prev['utility'] and now['harm']<=prev['harm']
        accepted=better(dev) and better(cal)
        if accepted:
            parent=best
            if agent:
                step=ans['step']
        history.append(dict(round=g,winner=best,dev=rates[idx],accepted=accepted,
                            origin='mutation' if idx>=4 else 'proposal',parent=parent,step=step))
    return dict(policy=parent,history=history)


def fit(root,poses=Path('work/pe200/poses')):
    data=rows(root,poses,{'dev','cal'})
    dev,cal=([r for r in data if r['split']==s]for s in ('dev','cal'))
    stamp=digest(model.encode(data))
    dest=root/'frozen.json'
    if dest.exists():
        if json.loads(dest.read_text())['stamp']!=stamp:
            raise ValueError('New experiment directory required')
        return
    agent=search(dev,cal,root,True)
    controls=[search(dev,cal,root,False,i)['policy']for i in range(100)]
    model.save(dest,dict(stamp=stamp,agent=agent,random=controls,names=NAMES))
    print(agent,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('poses',type=Path)
    args=p.parse_args()
    fit(args.root,args.poses)
