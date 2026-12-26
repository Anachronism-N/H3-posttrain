"""Paired H3 text intervention with an untouched PE3 control. No source pose at scoring."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from .rollout import h3, MS

CASES={148:'side',197:'side',143:'side',168:'direction',123:'direction',198:'direction'}
COMMANDS={
    'side':['Raise the screen-left hand above the head and lower the screen-right hand to the hip.',
            'Raise the screen-right hand above the head and lower the screen-left hand to the hip.'],
    'direction':['Sweep both hands upward from the chest to above the head.',
                 'Sweep both hands downward from the chest to the hips.']}


def prompts(row,kind,context):
    if context not in ('dense','short'):raise ValueError(context)
    lead=' '.join(e['text']for e in row['events']if e['f'][1]<24)
    tail=' '.join(e['text']for e in row['events']if e['f'][0]>56)
    if context=='short':
        lead='Start with a gentle knee bounce and a side step.'
        tail='Finish with a side step and lower the arms.'
    if not lead or not tail:raise ValueError('Missing context')
    return [' '.join([lead,'Face forward and bring both hands to chest height.',
             'In the middle of the dance, keep the chest facing forward.',cmd,
             'Hold briefly, then bring both hands back to chest height.',tail])
            for cmd in COMMANDS[kind]]


def build(captions,videos,bundle):
    bundle.mkdir(parents=True,exist_ok=False)
    records=[]
    for row in map(json.loads,captions.read_text().splitlines()):
        n=row['case']
        if n not in CASES:continue
        kind=CASES[n]
        uid=row['id']
        v=videos/(uid+'.mp4')
        if h3.source(v)['sha256']!=row['video_sha256']:raise ValueError('Wrong source')
        pic=bundle/f'{n}.png'
        subprocess.run([os.getenv('FFMPEG','ffmpeg'),'-v','error','-i',str(v),'-frames:v','1',
                        '-threads','1',str(pic)],check=True)
        entries={k:prompts(row,kind,k)for k in ('dense','short')}
        records.append(dict(case=n,kind=kind,id=uid,image=pic.name,sha256=h3.source(pic)['sha256'],
                            original=row['caption'],**entries))
    if sorted(r['case']for r in records)!=sorted(CASES):raise ValueError('Incomplete cases')
    h3.atomic_json(bundle/'manifest.json',records)


def inputs(bundle,record,context):
    path=bundle/record['image']
    if h3.source(path)['sha256']!=record['sha256']:raise ValueError('Image mismatch')
    pair=record[context]
    a,b=COMMANDS[record['kind']]
    if pair[0].count(a)!=1 or pair[0].replace(a,b)!=pair[1]:raise ValueError('Unmatched edit')
    texts=dict(A=pair[0],B=pair[1])
    if context=='dense':texts['original']=record['original']
    return [dict(id=f"case{record['case']}_{context}_{key}",image_path=str(path.resolve()),
                motion_caption=t,caption_version='pe3_'+key,arm=key,kind=record['kind'])
            for key,t in texts.items()]


def group(pipe,condition,row,args,out,geometry):
    samples=[]
    for seed in args.seeds:
        frames,details=h3.sample_cached(pipe,condition,args.steps,seed,args.flow_shift)
        path=out/f"{row['id']}-{seed}.mp4"
        media=h3.write_video(path,frames,geometry)
        del frames
        samples.append(dict(seed=seed,video=path.name,sha256=h3.source(path)['sha256'],
                            media=media,sampling=details))
    return dict(kind=row['kind'],arm=row['arm'],samples=samples)


def run_case(root,bundle,record,context,seeds,weights):
    directory=root/f"{record['case']}-{context}"
    directory.mkdir(parents=True,exist_ok=False)
    rows=inputs(bundle,record,context)
    path=directory/'inputs.json'
    h3.atomic_json(path,rows)
    h3.captions(path,len(rows))
    h3.atomic_json(directory/'plan.json',dict(seeds=seeds,clips=len(rows)*len(seeds),
                                          kind=record['kind'],inputs_sha256=h3.source(path)['sha256']))
    if weights is None:return
    cache=directory/'cache'
    subprocess.run([sys.executable,str(MS/'h3_video_infer.py'),'--cache-only',
                    '--caption-json',str(path),'--limit',str(len(rows)),
                    '--weights-root',str(weights),'--out',str(cache)],check=True)
    args=SimpleNamespace(out=directory/'generated',limit=len(rows),caption_json=path,seeds=seeds,
                         weights_root=weights,cache_only=False,condition_cache=cache,lora=None,
                         cfg=1.,steps=50,seed=42,flow_shift=12.)
    h3.run(args,group)


def response(xy,valid,score,kind,start=24,end=56):
    """Signed response measured at a common middle window. Missing != execution."""
    x=xy[start:end+1]
    ok=valid[start:end+1].astype(bool)&(score[start:end+1]>=.35)&np.isfinite(x).all(-1)
    visible=ok[:,[2,4,5,7,8,11]].all(1)
    if visible.mean()<.7:return None
    scale=np.median(np.linalg.norm(((x[:,2]+x[:,5]-x[:,8]-x[:,11])/2)[visible],axis=1))
    if not np.isfinite(scale) or scale<80:return None
    gap=x[:,5,0]-x[:,2,0]
    if kind=='side':
        visible &= abs(gap)>.26*scale
        value=np.sign(gap)*(x[:,7,1]-x[:,4,1])/scale
    elif kind=='direction':
        # Both hands must be high or low: compare peak excursions from the chest.
        h=(x[:,[2,5],1]-x[:,[4,7],1])/scale+.26
        value=np.where(h.min(1)>0,h.min(1),np.minimum(h.max(1),0))
    else:raise ValueError(kind)
    if visible.mean()<.7:return None
    low,high=np.quantile(value[visible],[.15,.85])
    return float(max(high,0)+min(low,0))


def evaluate(root,scail):
    import dwpose_full_extract as dw
    from .evaluate import pose
    dw.SCAIL=scail.resolve()
    model=dw.load_wholebody()
    rows=[]
    for p in sorted(root.glob('*/plan.json')):
        plan=h3.read_json(p)
        d=p.parent/'generated'
        run=h3.read_json(d/'run_complete.json')
        if not run['complete'] or h3.source(p.parent/'inputs.json')['sha256']!=plan['inputs_sha256']:
            raise ValueError('Incomplete or mismatched run')
        values={}
        for uid in run['completed_ids']:
            audit=h3.read_json(d/(uid+'.audit.json'))
            for item in audit['group']['samples']:
                video=d/item['video']
                if h3.source(video)['sha256']!=item['sha256']:raise ValueError('Media mismatch')
                obs=pose(video,model,dw)
                key=(item['seed'],audit['group']['arm'])
                if key in values:raise ValueError('Duplicate output')
                values[key]=response(obs['xy'],obs['valid'],obs['score'],plan['kind'])
        for seed in plan['seeds']:
            a,b=values[seed,'A'],values[seed,'B']
            rows.append(dict(case_context=p.parent.name,kind=plan['kind'],seed=seed,A=a,B=b,
                         delta=None if a is None or b is None else a-b,
                         passed=a is not None and b is not None and a>.25 and b<-.25))
    if not rows:raise ValueError('No plans')
    h3.atomic_json(root/'action_scores.json',rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['build','plan','generate','evaluate'])
    p.add_argument('root',type=Path)
    for field in ('captions','videos','weights','scail','bundle'):p.add_argument('--'+field,type=Path)
    p.add_argument('--case',type=int,choices=CASES)
    p.add_argument('--context',choices=['short','dense'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43])
    args=p.parse_args()
    if args.phase=='build':
        if not args.captions or not args.videos:p.error('Supply captions and videos')
        return build(args.captions,args.videos,args.root)
    if args.phase=='evaluate':
        if not args.scail:p.error('Supply SCAIL root')
        return evaluate(args.root,args.scail)
    if not args.bundle or len(set(args.seeds))!=len(args.seeds):p.error('Need bundle and unique seeds')
    if args.phase=='generate' and not (args.weights and args.case and args.context):
        p.error('Use one --case and --context per GPU process and supply --weights')
    records=h3.read_json(args.bundle/'manifest.json')
    if set(r['case']for r in records)!=set(CASES) or len(records)!=len(CASES):p.error('Invalid bundle')
    for r in records:
        if args.case and args.case!=r['case']:continue
        for context in ([args.context] if args.context else ['short','dense']):
            run_case(args.root,args.bundle,r,context,args.seeds,args.weights if args.phase=='generate' else None)


if __name__=='__main__':
    main()
