"""Evolve and evaluate a task-specific visual QA skill with a frozen output contract."""
import hashlib
import json
import numpy as np
from pathlib import Path as P
import random
import concurrent.futures as cf
from .rsi_trial import read,dump
from . import vision,model


def prepare(source,poses,exclude,out):
    used={r['sha']for r in read(exclude)}
    others=[r for r in read(source)if r['case']<=200 and r['video_sha256']not in used]
    rng=random.Random(843)
    ls={r['id']:list(options(r,poses))for r in others}
    meta={r['id']:r for r in others}
    jobs=[(part,y)for part,count in [('dev',5),('cal',5),('test',10)]for y in LABELS for _ in range(count)]
    for attempt in range(200):
        picked=set()
        result=[]
        rng.shuffle(jobs)
        for split,y in jobs:
            pool=[u for u,v in ls.items() if meta[u]['video_sha256'] not in picked and any(t[0]==y for t in v)]
            if not pool:break
            u=rng.choice(pool)
            _,a,b,z=max([t for t in ls[u] if t[0]==y],key=lambda t:t[-1])
            picked.add(meta[u]['video_sha256'])
            result.append(dict(id=u,n=meta[u]['case'],sha=meta[u]['video_sha256'],f=[a,b],
                 task='side' if y in ('left','right')else 'motion',target=y,split=split,margin=float(z)))
        if len(result)==len(jobs):break
    if len(result)!=len(jobs):raise ValueError('Not enough disjoint clips')
    out.mkdir(exist_ok=True,parents=True)
    dest=out/'jobs.jsonl'
    if dest.exists() and read(dest)!=result:raise ValueError('New output directory required')
    dump(dest,result)


LABELS=['left','right','up','down']
TASK={
'side':'Which shoulder at the start belongs to the higher wrist throughout these frames? Use viewer screen coordinates. Answer left, right or unknown.',
'motion':'From first to last, which way do BOTH wrists move vertically relative to their own shoulders? Answer up, down or unknown.'}
BASE='Track both arms carefully. Answer only from visible evidence.'
CONTRACT='Consecutive dance frames, 16 fps. Return JSON {"evidence":"brief observation","answer":"one word"}. '

def batch(out,media,data,skill,version,repeats,workers=4):
    def check(r):
        clip=media/(r['id']+'.mp4')
        if hashlib.sha256(clip.read_bytes()).hexdigest()!=r['sha']:
            raise ValueError('Mismatched video')
        frames=vision.decode(clip)
        imgs=vision.view(frames,*r['f'],width=370)
        prompt=CONTRACT+TASK[r['task']]+' '+skill
        def parse(o):
            val=o['answer'].lower().replace('screen-','').strip(' .')
            if val not in LABELS+['unknown'] or not isinstance(o['evidence'],str):
                raise ValueError('Invalid answer')
            return dict(answer=val,evidence=o['evidence'][:220])
        votes=[model.ask(out/r['id'],version+'-'+str(j),prompt,imgs,parse) for j in range(repeats)]
        return dict(**r,votes=votes)
    with cf.ThreadPoolExecutor(workers)as pool:
        results=list(pool.map(check,data))
    dump(out/(version+'-'+data[0]['split']+'.jsonl'),results)
    return results

def baseline(out,media):
    rows=read(out/'jobs.jsonl')
    for s in ['dev','cal']:
        batch(out,media,[r for r in rows if r['split']==s],BASE,'base',3)
        print('done',s,flush=True)
def options(r,poses):
 uid=r['id'];f=poses/(uid+'.npz')
 assert hashlib.sha256(f.read_bytes()).hexdigest()==r['pose_sha256']
 data=np.load(f)
 pts=data['xy']
 for e in r['events']:
  a,b=e['f']
  if b-a<2 or b-a>7:continue
  x=pts[a:b+1]; j=[2,3,4,5,6,7,8,11]
  if not data['valid'][a:b+1,j].all() or not np.isfinite(x[:,j]).all() or data['score'][a:b+1,j].min()<.45:continue
  s=np.median(np.linalg.norm(x[:,[2,5]]-x[:,[8,11]],axis=2))
  dx=x[:,5,0]-x[:,2,0]
  if s<95 or np.min(abs(dx))<.32*s or not np.all(dx[0]*dx>0)or np.max(abs(np.diff(x[:,2:8],axis=0)))>.55*s:continue
  y=x[:,[4,7],1];dy=(y-x[:,[2,5],1])/s;h=np.sign(dx)*(y[:,1]-y[:,0])/s
  if np.min(abs(h))>.48 and (h*h[0]>0).all():yield ('left'if h[0]>0 else 'right',a,b,min(abs(h)))
  for sign,name in ((1,'down'),(-1,'up')):
   z=min(min(sign*(dy[-1]-dy[0])),min(sign*(y[-1]-y[0]))/s)
   if z>.22 and np.min(np.diff(dy*sign,axis=0))>-.12:yield(name,a,b,z)


def measure(rows,index=0):
    truth=[r['target']for r in rows]
    pred=[r['votes'][index]['answer']for r in rows]
    f1=[]
    for label in LABELS:
        denom=truth.count(label)+pred.count(label)
        tp=sum(a==b==label for a,b in zip(truth,pred))
        f1.append(2*tp/denom if denom else 0)
    wins=[a==b for a,b in zip(truth,pred)]
    return dict(n=len(rows),correct=sum(wins),side=sum(w for r,w in zip(rows,wins) if r['task']=='side'),
                motion=sum(w for r,w in zip(rows,wins) if r['task']=='motion'),macro_f1=sum(f1)/4,
                wrong=len(wins)-sum(wins)-pred.count('unknown'),abstain=pred.count('unknown'))


def noise(cal):
    totals=[measure(cal,k)['correct']for k in range(3)]
    return max(totals)-min(totals)


def improves(new,old,band):
    return (new['correct']>old['correct']+band and new['wrong']<=old['wrong'] and
            new['abstain']<=old['abstain'] and new['side']>=old['side'] and new['motion']>=old['motion'])


def propose(out,g,dev,skill,archive):
    bad=[dict(i=i,task=r['task'],reference=r['target'],observation=r['votes'][0])for i,r in enumerate(dev)
         if r['votes'][0]['answer']!=r['target']]
    if not bad:return None
    q="""Revise one visual verification skill for a dance captioner. At 16 fps the task is either to
identify which screen shoulder connects to the higher wrist, or to report the vertical motion shared
by both wrists relative to their shoulders. The questions and output schema are fixed. The reference
comes from 2D tracks and can be noisy. Diagnose development failures and propose a MINIMAL general
replacement skill. Improve via a concrete visual check. No example ids or answers in the skill, no
answer priors, no code, no format changes. Retain useful instructions. Do not repeat previous attempts.
Return JSON {"hypothesis":"mechanism","targets":[one or more failed integer indices],
"skill":"short English instructions, 40 to 520 characters"}.
"""+model.encode(dict(current=skill,errors=bad,history=archive))
    if g==3:
        q+="""
Immutable task contract: labels left and right refer ONLY to the two edges of the image,
never to a dancer's own body side. The previous proposals violated this contract by asking
for body-relative answers. The question uses the WRIST with smaller image y, not relative
height, for the side task. Trace it to its shoulder, then report which shoulder is closer to
the LEFT or RIGHT edge as seen on screen. Design a check using image edges and smaller vs
larger horizontal pixel coordinates. Require visual evidence to state this edge explicitly.
Retain the shared vertical movement task. Never say to convert to body sides."""
    def validate(o):
        if g==3 and ('screen' not in o['skill'].lower() or 'edge' not in o['skill'].lower()
                     or 'anatom' in o['skill'].lower().replace('do not use anatomical terms','')):
            raise ValueError('Use screen edges explicitly. No anatomical convention.')
        if (not isinstance(o['hypothesis'],str) or not isinstance(o['skill'],str) or
            not 40<=len(o['skill'])<=520 or not o['targets'] or
            not set(o['targets'])<={r['i']for r in bad} or any(x.isdigit()for x in o['skill'])
            or o['skill']==skill or any(h['skill']==o['skill']for h in archive)):
            raise ValueError('Unique bounded English skill, no digits, target failure ids only')
        return o
    return model.ask(out/'proposals','skill'+str(g),q,validate=validate)


def fit(out,media):
    if (out/'test.json').exists():raise ValueError('No refitting after test')
    if (out/'lock.json').exists():raise ValueError('Already frozen')
    dev=read(out/'base-dev.jsonl')
    cal=read(out/'base-cal.jsonl')
    assert {r['split'] for r in dev}=={'dev'} and {r['split'] for r in cal}=={'cal'}
    band=noise(cal)
    skill=BASE
    archive=[]
    log=[]
    for g in (1,2,3):
        ans=propose(out,g,dev,skill,archive)
        if ans is None:break
        name='v'+str(g)
        jobs=read(out/'jobs.jsonl')
        trial=batch(out,media,[r for r in jobs if r['split']=='dev'],ans['skill'],name,1)
        assert [r['id']for r in trial]==[r['id']for r in dev]
        hits=sum(trial[i]['target']==trial[i]['votes'][0]['answer'] for i in set(ans['targets']))
        # Run all calibration calls for diagnosis, never reveal their details to the proposer.
        valid=batch(out,media,[r for r in jobs if r['split']=='cal'],ans['skill'],name,1)
        accept=bool(hits and measure(trial)['correct']>measure(dev)['correct'] and
                    improves(measure(valid),measure(cal),band))
        item=dict(**ans,dev=measure(trial),target_hits=hits,accepted=accept)
        archive.append(item)
        log.append(dict(**item,cal=measure(valid)))
        if accept:
            skill,dev,cal=ans['skill'],trial,valid
        model.save(out/('round'+str(g)+'.json'),log[-1])
        print(name,hits,accept,flush=True)
    shadow=max(log,key=lambda x:x['dev']['correct'])['skill'] if log else skill
    model.save(out/'lock.json',dict(skill=skill,dev_shadow=shadow,noise=band,history=log,
               jobs_sha=hashlib.sha256((out/'jobs.jsonl').read_bytes()).hexdigest()))


def test(out,media):
    lock=json.loads((out/'lock.json').read_text())
    if lock['jobs_sha']!=hashlib.sha256((out/'jobs.jsonl').read_bytes()).hexdigest():
        raise ValueError('Changed pool')
    # The development winner is an explicitly non-deployable diagnostic, fixed before test.
    jobs=[r for r in read(out/'jobs.jsonl')if r['split']=='test']
    results={}
    cache={}
    for name,skill in [('base',BASE),('deployed',lock['skill']),('shadow',lock['dev_shadow'])]:
        if skill not in cache:
            cache[skill]=batch(out,media,jobs,skill,name,1)
        results[name]=measure(cache[skill])
    model.save(out/'test.json',results)
    print(results,flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Small controlled skill updates on PE motion QA')
    p.add_argument('out',type=P)
    p.add_argument('media',type=P)
    p.add_argument('mode',choices=['prepare','baseline','fit','test'])
    p.add_argument('--captions',type=P)
    p.add_argument('--poses',type=P)
    p.add_argument('--exclude',type=P)
    args=p.parse_args()
    if args.mode=='prepare':
        if not all((args.captions,args.poses,args.exclude)):
            p.error('prepare requires --captions, --poses and --exclude')
        prepare(args.captions,args.poses,args.exclude,args.out)
        raise SystemExit
    {'baseline':baseline,'fit':fit,'test':test}[args.mode](args.out,args.media)
