"""Validate the original pose format and anchor extra observations to source events."""
import json
import numpy as np
from .spatial import spatial

JOINTS = {2:'right_shoulder',5:'left_shoulder',8:'right_hip',11:'left_hip',
          10:'right_ankle',13:'left_ankle',14:'right_eye',15:'left_eye',
          4:'right_wrist',7:'left_wrist',18:'left_big_toe',20:'left_heel',
          21:'right_big_toe',23:'right_heel'}
def geometry(z):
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
    return x, s, usable



def observations(r,p,screened=None):
    k=r['id'];extra=spatial(p)
    # Carry over actual selected-frame decisions only, including the rejected examples.
    if screened:
        assert screened['source_group_id']==r['video_sha256']
        for old in screened['events']:
            for e in extra:
                if old['kind']==e['kind'] and min(old['last'],e['last'])>max(old['first'],e['first']):
                    if old['review']=='uncertain':e['flags'].append('prior_visual_uncertainty')
                    e.setdefault('review_refs',[]).append(old['uid'])
    for i,f in enumerate(extra):
        f['event_id']=f'x{i:04d}'
        f['status']='review' if f['flags']else 'observed_2d'
    starts=[]
    for e in r['events']:
        ss=e['support'];idx=ss['frame_indices'];a,b=idx[0],idx[-1]
        right=ss['signal'].startswith('right_');j=4 if right else 7
        track=('leg_' if e['kind']=='knee'else 'arm_')+('A'if right else 'B')
        starts.append((a,b,track))
    for f in extra:
        # Attribute matches only where the original wrist actually moves in the right direction.
        if f['kind'].startswith('cross_'):
            f['anchors']=[e['event_id'] for e,(a,b,t) in zip(r['events'],starts) if t==f['track'] and e['kind']=='vertical' and
                e['direction']==(-1 if f['kind'].endswith('_up') else 1) and min(f['last'],b)-max(f['first'],a)>=2]
    return extra
