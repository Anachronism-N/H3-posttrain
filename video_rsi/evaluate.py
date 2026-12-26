"""Scoring for generated H3 videos only. No access to source tracks or source video."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from .rollout import h3
from .timing import contrasts, tracks, metric
from .rgb import judge, clauses

# Frozen first accepted rule. No refitting on generated videos.
POLICY = dict(weights=[0,0,0,0,1,1,0,0,0,0],lag=1,radius=0)


def pose(video,model,dw):
    # Decode at the original H3 spatial resolution, use the RGB judge's time base.
    buf = subprocess.check_output([h3.ffmpeg_binary(),'-v','error','-i',str(video),
                                   '-vf','fps=16','-frames:v','81','-pix_fmt','bgr24',
                                   '-f','rawvideo','-'])
    frames = np.frombuffer(buf,np.uint8).reshape(81,1280,704,3)
    return dw.pack_observations((model(f.copy()) for f in frames),16,1280,704,video.stem)


def beat_score(data,beats):
    curves = tracks(data['xy'],data['score'],data['valid'])
    if curves is None:
        return None
    f = contrasts(curves,beats)
    return None if f is None else float(metric(f,POLICY))


def compare(rows):
    groups = {}
    for r in rows:
        slot = groups.setdefault((r['id'],r['seed']),{})
        if r['mode'] in slot:
            raise ValueError('Duplicate candidate')
        slot[r['mode']] = r
    results = []
    for (uid,seed),g in groups.items():
        if set(g)!={'native','beat','half'}:
            raise ValueError('Incomplete matched-seed group')
        d = dict(id=uid,seed=seed)
        for field in ('timing','action'):
            for base in ('native','half'):
                a,b = g['beat'].get(field),g[base].get(field)
                d[field+'_vs_'+base] = a-b if a is not None and b is not None else None
        results.append(d)
    return results


def main():
    import dwpose_full_extract as dw
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--scail',type=Path,required=True)
    p.add_argument('--rgb',action='store_true',help='Send generated RGB sheets and action checks to Bailian')
    args = p.parse_args()
    dw.SCAIL = args.scail.resolve()
    model = dw.load_wholebody()
    generated = args.root/'generated'
    run = h3.read_json(generated/'run_complete.json')
    if not run['complete']:
        raise ValueError('Generation incomplete')
    rows = []
    for uid in run['completed_ids']:
        audit = h3.read_json(generated/(uid+'.audit.json'))
        for sample in audit['group']['samples']:
            v = generated/sample['video']
            if h3.source(v)['sha256']!=sample['sha256']:
                raise ValueError('Video hash mismatch')
            data = pose(v,model,dw)
            t = beat_score(data,audit['group']['beats_s'])
            r = dict(id=uid,seed=sample['seed'],mode=sample['control']['mode'],video=v.name,timing=t,
                     tracked=float(data['tracked'].mean()))
            if args.rgb:
                obs = judge(v,clauses(audit['motion_caption']),args.root/'rgb'/v.stem)
                r.update(visual=obs,action=obs['action'] if obs['hits']>=3 and not obs['severe'] else None)
            rows.append(r)
    output = args.root/('scores-rgb.json' if args.rgb else 'scores.json')
    h3.atomic_json(output,dict(rows=rows,paired=compare(rows),policy=POLICY))


if __name__=='__main__':
    main()
