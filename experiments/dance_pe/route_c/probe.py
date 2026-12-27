"""Propose review windows from a SOL61 + DWPose shard. No labels are approved.
Python >= 3.10, NumPy >= 1.24. See README.md for sampling and limitations.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import io
import json
import tarfile
import numpy as np

# Dataset-specific 704x1280, 16 fps contract. Indices checked against embedded names.
JOINTS = {2:'right_shoulder',5:'left_shoulder',8:'right_hip',11:'left_hip',
          10:'right_ankle',13:'left_ankle',14:'right_eye',15:'left_eye',
          4:'right_wrist',7:'left_wrist',18:'left_big_toe',20:'left_heel',
          21:'right_big_toe',23:'right_heel'}
BASE = [2,5,8,11]
GROUPS = {'ankles': [[10,13]], 'feet': [[10,13,18,20,21,23]],
          'either_wrist_eyes': [[4,14,15],[7,14,15]], 'both_wrists_eyes': [[4,7,14,15]]}


def support(mask):
    return {key: any(np.lib.stride_tricks.sliding_window_view(
        mask[:,BASE+part].all(1),9).all(-1).any() for part in choices)
        for key, choices in GROUPS.items()}


def propose(x, mask):
    """First qualifying 9-frame window per transition. All coordinates are 2D."""
    shoulder = x[:,[2,5]].mean(1)
    hip = x[:,[8,11]].mean(1)
    scale = np.linalg.norm(shoulder-hip,axis=1)
    stable = mask[:,BASE].all(1) & (scale >= 60) & (hip[:,1]-shoulder[:,1] > .80*scale)
    out = []
    for kind, js in [('ankle_gap',[10,13]),('wrist_height',[4,14,15]),('wrist_height',[7,14,15])]:
        ok = stable & mask[:,js].all(1)
        if kind == 'ankle_gap':
            diff = x[:,13,0]-x[:,10,0]
            raw = np.abs(diff)
        else:
            y = x[:,js[0],1]
            raw = shoulder[:,1]-y
            above = np.min(x[:,[14,15],1],axis=1)-y
        for start in np.flatnonzero(np.lib.stride_tricks.sliding_window_view(ok,9).all(1)):
            start = int(start)
            sl = slice(start,start+9)
            z = scale[sl]
            # Reject strong scale changes, large jumps, reversals and ankle crossings.
            if z.max() > 1.15*z.min():
                continue
            u = float(np.median(z))
            v = raw[sl]/u
            delta = np.diff(v)
            if np.abs(delta).max() > .45 or abs(v[-1]-v[0]) < .80*np.abs(delta).sum():
                continue
            if kind == 'ankle_gap':
                if not (np.all(diff[sl] > 0) or np.all(diff[sl] < 0)):
                    continue
                if v[:3].max() <= .48 and v[-3:].min() >= 1.00:
                    action = 'ankle_gap_increases'
                elif v[:3].min() >= 1.00 and v[-3:].max() <= .48:
                    action = 'ankle_gap_decreases'
                else:
                    continue
            else:
                if not (v[:3].max() <= -.10 and min(above[sl][-3:]) >= .10*u):
                    continue
                if np.max(np.linalg.norm(np.diff(x[sl,js[0]]-shoulder[sl],axis=0),axis=1)) > .48*u:
                    continue
                action = 'wrist_below_shoulders_to_above_eyes'
            if any(a['candidate']==action and a['indices']==js and a['last'] >= start for a in out):
                continue
            out.append(dict(candidate=action, indices=js, first=start, last=start+8,
                            first_s=start/16, last_s=(start+8)/16,
                            min_score_required=.6, projected_values=np.round(v,3).tolist(),
                            torso_px=round(u,2)))
    return sorted(out, key=lambda a:(a['first'],a['candidate'],a['indices']))


def analyze(z):
    layout = json.loads(str(z['joint_layout']))
    if (str(z['schema'])!='ms_fullvideo_pose2d_cache_v1'
        or layout['coordinate_system']!='pixel_xy' or layout['joint_count']!=134
        or not all(layout['names'][j]==name for j,name in JOINTS.items())
        or not np.array_equal(z['frame_indices'],np.arange(81))
        or not np.allclose(z['times'],np.arange(81)/16,atol=1e-6,rtol=0)
        or z['xy'].shape!=(81,134,2) or z['valid'].shape!=(81,134)
        or z['score'].shape!=(81,134) or z['tracked'].shape!=(81,)):
        raise ValueError('Unexpected layout or timeline')
    x = z['xy'].astype(float)
    s = z['score']
    usable = (z['valid'] & z['tracked'][:,None] & np.isfinite(s)
              & np.isfinite(x).all(2) & (x>=0).all(2) & (x<[704,1280]).all(2))
    check = {str(k):support(usable & (s>=k)) for k in [.3,.45,.6,.75]}
    return check, propose(x,usable & (s>=.6))


def audit(archive, captions, limit, output):
    # A plain tar is scanned twice to avoid retaining arrays for the whole shard.
    names = {}
    with tarfile.open(archive,'r:') as t:
        for m in t:
            if not m.isfile() or not m.name.endswith('/pose.npz'):
                continue
            key = m.name.split('/')[-2]
            if key in names:
                raise ValueError('Duplicate pose ID')
            names[key]=m.name
            if limit and len(names)==limit:
                break
    if not names or (limit and len(names)<limit):
        raise ValueError('Insufficient pose members')
    matched = {}
    with open(captions,encoding='utf8') as fh:
        for line in fh:
            c = json.loads(line)
            if c['id'] in names:
                if c['id'] in matched:
                    raise ValueError('Duplicate caption ID')
                matched[c['id']]=c
    stats = Counter(scanned=len(names),unmatched=len(names)-len(matched))
    seen = set()
    with tarfile.open(archive,'r:') as t, output.open('x',encoding='utf8') as f:
        for sid,m in names.items():
            if sid not in matched:
                continue
            c = matched[sid]
            raw = t.extractfile(m).read()
            with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                if (str(z['id'])!=sid or str(z['video_sha256'])!=c['source_group_id']
                    or str(z['split'])!=c['split'] or c['caption_version']!='sol61_choreo_text_v2'
                    or 'normalized_704x1280/' not in c['video_path']):
                    raise ValueError('Mismatched pose, caption or source format: '+sid)
                if c['gate'] is not True:
                    stats['failed_caption_gate']+=1
                    continue
                checks,events = analyze(z)
            stats['accepted_for_probe']+=1
            seen.add(c['source_group_id'])
            for k,groups in checks.items():
                stats.update({'support_'+k+'_'+g:int(b) for g,b in groups.items()})
            stats['windows']+=len(events)
            stats['clips_with_candidate']+=int(bool(events))
            stats.update('window_'+a['candidate'] for a in events)
            stats.update('clips_'+a for a in sorted(set(a['candidate'] for a in events)))
            f.write(json.dumps(dict(id=sid,video_sha256=c['source_group_id'],split=c['split'],
                npz_sha256=hashlib.sha256(raw).hexdigest(),support=checks,windows=events,
                training_eligible=False,review_status='unverified'))+'\n')
    stats['distinct_sources']=len(seen)
    return dict(stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('captions',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--limit',type=int,default=227,help='Number of pose members, 0 for full shard')
    a=p.parse_args()
    print(json.dumps(audit(a.archive,a.captions,a.limit,a.output),indent=2,sort_keys=True))
