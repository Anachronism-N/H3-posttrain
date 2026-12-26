"""Matched-seed intervention in the target video temporal RoPE coordinates only."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

MS = Path(__file__).resolve().parents[1]/'scripts_omnidance/exp/ms'
sys.path.insert(0,str(MS))
import h3_video_infer as h3


def grid(t, beats, mode, strength=.28):
    """Phase-dependent local clock rate integrated over nonuniform H3 token spans."""
    b = np.asarray(beats,dtype=float)
    if (len(b)<3 or b[0]<0 or b[-1]>5.2 or not np.isfinite(b).all()
            or np.min(np.diff(b))<.2 or not 0<strength<=.5):
        raise ValueError('Invalid beat times or strength')
    if mode=='native':
        return t.copy()
    if mode not in ('beat','half'):
        raise ValueError(mode)
    # H3 time positions use units of 1/40 sec (5/3 per frame at 24 fps).
    seconds = (t-t[0])/40.
    n = np.arange(len(b))
    phase = np.interp(seconds,b,n)
    left,right = seconds<b[0],seconds>b[-1]
    phase[left] = (seconds[left]-b[0])/(b[1]-b[0])
    phase[right] = n[-1]+(seconds[right]-b[-1])/(b[-1]-b[-2])
    # Exact integral of cos(2 pi phase) on each piecewise-linear interval.
    periods = np.diff(b)
    period = periods[np.clip(np.floor(phase).astype(int),0,len(periods)-1)]
    offset = period*np.sin(2*np.pi*phase)/(2*np.pi)
    offset -= np.interp(seconds,seconds[[0,-1]],offset[[0,-1]])
    adjusted = t+40*strength*(1 if mode=='beat' else -1)*offset
    if np.any(np.diff(adjusted)<=0):
        raise ValueError('Non-monotone temporal grid')
    return adjusted


def intervene(condition, beats, mode, strength):
    import torch
    packed = condition['packed']
    pos = packed['img_position_ids']
    n = condition['video_latent_shape'][2]
    ref = len(condition['ref_visual_anchor'])
    ix = packed['img_pos'][ref:].long()
    if n!=37 or len(ix)%n or pos.ndim!=3 or pos.shape[0]!=1 or not pos.is_floating_point():
        raise ValueError('Expected H3 124-frame target')
    before = pos[0,ix,0].reshape(n,-1)
    t = before[:,0].double().cpu().numpy()
    if not (before==before[:,:1]).all() or not np.allclose(np.diff(t),np.resize([1,4,4,4,4],n-1)*5/3,atol=.002):
        raise ValueError('Incompatible H3 temporal layout')
    adjusted = grid(t,beats,mode,strength)
    meta = dict(mode=mode, strength=0 if mode=='native' else strength,
                shift_ms=((adjusted-t)*25).round(4).tolist())
    if mode=='native':
        return condition,meta
    modified = pos.clone()
    modified[0,ix,0] = torch.as_tensor(adjusted,device=pos.device,dtype=pos.dtype).repeat_interleave(len(ix)//n)
    if not torch.all(torch.diff(modified[0,ix,0].reshape(n,-1)[:,0])>0):
        raise ValueError('Grid collapsed after casting')
    return dict(condition,packed=dict(packed,img_position_ids=modified)),meta


def records(data,limit):
    def read(name):
        with (data/(name+'.jsonl')).open() as f:
            return list(map(json.loads,f))
    clock = {r['id']: r for r in read('rhythm')}
    rows = []
    for i,(p,r) in enumerate(zip(read('pairs'),read('index'),strict=True)):
        path = data/p['image']
        if (i!=r['row'] or h3.source(path)['sha256']!=r['image_sha256'] or
                hashlib.sha256(p['caption'].encode()).hexdigest()!=r['caption_sha256']):
            raise ValueError('Pair integrity mismatch')
        uid = r['id']
        if uid not in clock or not clock[uid]['beats_s']:
            continue
        beats = clock[uid]['beats_s']
        grid(np.array([0.,200.]),beats,'native')
        rows.append(dict(id=uid, image_path=str(path.resolve()),motion_caption=p['caption'],
                         caption_version=r['caption_version'], beats_s=beats, split=r['split']))
        if len(rows)==limit:
            return rows
    raise ValueError('Insufficient pairs with beats')


def group(pipe,condition,row,args,out,geometry):
    samples = []
    for seed in args.seeds:
        for mode in ('native','beat','half'):
            c,meta = intervene(condition,row['beats_s'],mode,args.strength)
            frames,details = h3.sample_cached(pipe,c,args.steps,seed,args.flow_shift)
            path = out/f"{row['id']}-{seed}-{mode}.mp4"
            media = h3.write_video(path,frames,geometry)
            del frames
            samples.append(dict(seed=seed,video=path.name,sha256=h3.source(path)['sha256'],
                                control=meta,media=media,sampling=details))
    return dict(beats_s=row['beats_s'],split=row['split'],samples=samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--weights-root',type=Path)
    parser.add_argument('--limit',type=int,choices=(1,2,3),default=3)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45])
    parser.add_argument('--strength',type=float,default=.28)
    parser.add_argument('--plan-only',action='store_true')
    args = parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or not 0<args.strength<=.5:
        parser.error('Seeds must be distinct and strength in (0, .5]')
    args.out.mkdir(parents=True,exist_ok=False)
    args.caption_json = args.out/'inputs.json'
    rows = records(args.data,args.limit)
    h3.atomic_json(args.caption_json,rows)
    h3.captions(args.caption_json,args.limit)
    h3.atomic_json(args.out/'plan.json',dict(seeds=args.seeds, strength=args.strength,
                  clips=3*len(args.seeds)*args.limit, controller=h3.source(__file__)))
    if not args.plan_only:
        if not args.weights_root:
            parser.error('Specify --weights-root')
        cache = args.out/'cache'
        subprocess.run([sys.executable,str(MS/'h3_video_infer.py'),'--cache-only',
                        '--caption-json',str(args.caption_json),'--limit',str(args.limit),
                        '--weights-root',str(args.weights_root),'--out',str(cache)],check=True)
        args.out = args.out/'generated'
        vars(args).update(cache_only=False,condition_cache=cache,lora=None,cfg=1.,steps=50,seed=42,flow_shift=12.)
        h3.run(args,group)


if __name__=='__main__':
    main()
