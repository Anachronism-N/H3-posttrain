"""Same-video opposite-action controls for PE3. No generation or reward training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import re
from concurrent.futures import ThreadPoolExecutor
from .rgb import ask, sheets

ALTS={'direction':['Both wrists move upward relative to the shoulders.',
                   'Both wrists move downward relative to the shoulders.'],
      'side':['The arm originating at the screen-left shoulder has the higher wrist.',
              'The arm originating at the screen-right shoulder has the higher wrist.']}


def select(captions,poses):
    import numpy as np
    pairs=[]
    for line in captions.read_text().splitlines():
        row=json.loads(line)
        path=poses/(row['id']+'.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['pose_sha256']:
            raise ValueError('Pose mismatch')
        with np.load(path) as p:
            xy=p['xy'].copy()
            xy[~p['valid'].astype(bool)|(p['score']<.35)]=np.nan
        y=xy[:,:,1]
        x=xy[:,:,0]
        scale=np.linalg.norm(xy[:,2]-xy[:,8],axis=1)
        if not np.isfinite(scale).any() or np.nanmedian(scale)<100:continue
        scale=np.nanmedian(scale)
        for kind in ('side','direction'):
            matches=[[],[]]
            for e in row['events']:
                a,b=e['f']
                t=e['text']
                s=slice(a,b+1)
                if a<2 or not 2<=b-a<=9 or e['flags']:continue
                if not np.isfinite(xy[s][:,[2,4,5,7]]).all():continue
                w=(y[s][:,[4,7]]-y[s][:,[2,5]])/scale
                if kind=='side':
                    if not np.all(x[s,5]-x[s,2]>.32*scale):continue
                    j=int(w[:,1].mean()<w[:,0].mean())
                    if not re.search('screen-'+('right' if j else 'left')+' (?:hand|arm|fist|wrist)',t,re.I):continue
                    score=(w[:,1-j]-w[:,j]).min()
                    if w[:,j].mean()>.12 or w[:,1-j].mean()<.22 or score<=.34:continue
                    if not np.all(y[s,4+3*j]<y[s,7-3*j]):continue
                else:
                    if not re.search('arm|fist|hand|wrist',t,re.I):continue
                    sign=1 if w[-1].mean()>w[0].mean() else -1
                    j=int(sign==1)
                    score=((w[-1]-w[0])*sign).min()
                    if score<=.27 or np.min(np.diff(w,axis=0)*sign)<=-.23:continue
                matches[j].append((round(float(score),4),a,b,t))
            if all(matches):
                target=[max(group) for group in matches]
                pairs.append(dict(kind=kind,case=row['case'],id=row['id'],windows=target,
                                  video_sha256=row['video_sha256'],margin=min(x[0]for x in target)))
    chosen=[]
    for kind in ('side','direction'):
        pool=[p for p in pairs if p['kind']==kind and p['id']not in {x['id']for x in chosen}]
        chosen+=sorted(pool,key=lambda p:-p['margin'])[:12]
    return chosen


def crop(images,a,b):
    from PIL import Image
    import io
    cards=[]
    for idx in range(a,b+1):
        im=Image.open(io.BytesIO(images[idx//9]))
        x,y=224*(idx%3),400*((idx%9)//3)
        buf=io.BytesIO()
        im.crop((x,y,x+224,y+400)).save(buf,format='JPEG',quality=95)
        cards.append(buf.getvalue())
    return cards


def run(row,videos,out,modes):
    video=videos/(row['id']+'.mp4')
    if hashlib.sha256(video.read_bytes()).hexdigest()!=row['video_sha256']:raise ValueError('Video mismatch')
    images=list(sheets(video))
    for mode in modes:
        for j,(_,a,b,_) in enumerate(row['windows']):
            pics=images if mode=='full' else crop(images,a,b)
            for flip in range(2):
                opts=ALTS[row['kind']][::1-2*flip]
                prompt=f"""Inspect ONLY frames {a} to {b} inclusive of the silent 16 fps dance.
Each frame has a number. Read sheets row-major. Screen left is the viewer's left.
Compare wrist positions relative to each shoulder. Trace the arm from the shoulder even if
wrists cross. For motion compare the first and final target frames. Choose the visually
supported statement or U if neither or uncertain. Do not infer from adjacent actions.
A: {opts[0]}
B: {opts[1]}
Return JSON {{"choice":"A" or "B" or "U","evidence":"one short visible observation"}}."""
                path=out/'calls'/f"{row['case']}-{mode}-{j}-{flip}.json"
                result=ask(prompt,path,pics)
                if result.get('choice') not in ['A','B','U']:raise ValueError(str(path))
    print('completed',row['case'],flush=True)


def report(out,rows,modes):
    results=[]
    summary=[]
    for mode in modes:
        for kind in ALTS:
            subset=[r for r in rows if r['kind']==kind]
            n=stable=correct=both=wrong=0
            for r in subset:
                ok=[]
                for j,(_,a,b,t) in enumerate(r['windows']):
                    votes=[]
                    for flip in range(2):
                        p=out/'calls'/f"{r['case']}-{mode}-{j}-{flip}.json"
                        choice=json.loads(p.read_text())['result']['choice']
                        votes.append(('AB'.index(choice)^flip) if choice in ('A','B')else -1)
                    agree=votes[0]==votes[1]!=-1
                    ok.append(agree and votes[0]==j)
                    wrong+=int(agree and votes[0]!=j)
                    stable+=int(agree)
                    correct+=int(ok[-1])
                    n+=1
                    results.append(dict(case=r['case'],id=r['id'],mode=mode,kind=kind,start=a,end=b,
                            source=t,target=ALTS[kind][j],alternative=ALTS[kind][1-j],
                            first=votes[0],swapped=votes[1],stable=agree,correct=ok[-1]))
                both+=int(all(ok))
            summary.append(dict(mode=mode,kind=kind,windows=n,stable=stable,correct=correct,
                                stable_wrong=wrong,pairs=len(subset),both=both))
    with (out/'results.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--captions',type=Path)
    p.add_argument('--poses',type=Path)
    p.add_argument('--videos',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--phase',choices=['select','score','report'],required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    pairs=args.out/'pairs.json'
    if args.phase=='select':
        rows=select(args.captions,args.poses)
        pairs.write_text(json.dumps(rows,indent=1))
        return
    rows=json.loads(pairs.read_text())
    modes=['local','full']
    if args.phase=='score':
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda row:run(row,args.videos,args.out,modes),rows))
    report(args.out,rows,modes)


if __name__=='__main__':
    main()
