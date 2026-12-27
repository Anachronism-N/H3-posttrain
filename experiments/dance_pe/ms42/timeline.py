"""Lossless source, local track identities, and exact concurrency on movement intervals."""
from collections import defaultdict
import numpy as np
from .transitions import phases

def sweep(windows):
    changes=defaultdict(lambda:[set(),set()])
    for name,a,b in windows:
        assert a<b
        changes[a][0].add(name);changes[b][1].add(name)
    active=set();blocks=[];prev=None
    for f,(begin,end) in sorted(changes.items()):
        if active:blocks.append([prev,f,sorted(active)])
        active.difference_update(end);active.update(begin);prev=f
    assert not active
    return blocks

def safety(p):
    x=p[:,:,:2];s=p[:,:,2];ok=p[:,:,3]>0
    sh=(x[:,2]+x[:,5])/2;hp=(x[:,8]+x[:,11])/2
    L=np.maximum(1,np.linalg.norm(hp-sh,axis=1))
    turns=np.abs(x[:,5,0]-x[:,2,0])<.20*L
    core=ok[:,[2,5,8,11]].all(1)&(L>=55)
    info={}
    for name,js in [('arm',[4,7]),('leg',[10,13])]:
        near=ok[:,js].all(1)&(np.linalg.norm(x[:,js[0]]-x[:,js[1]],axis=1)<.15*L)
        for side,j in zip('AB',js):
            good=core&ok[:,j]&ok[:,j-1]
            rel=x[:,j]-sh
            jump=np.r_[False,np.linalg.norm(np.diff(rel,axis=0),axis=1)>.60*L[1:]]
            # Conservative identity boundary. Never splice across an observed overlap.
            risk=(~good)|near|turns|jump
            info[name+'_'+side]=np.cumsum(risk).tolist()
    return info

def source_graph(ev,p):
    cumulative=safety(p)
    scores=p[:,:,2].T.tolist()
    previous={};meta={};windows=[]
    for e in ev:
        d=e['support'];sig=d['signal'];is_a=sig.startswith('right_')
        assert is_a or sig.startswith('left_')
        track=('leg_'if e['kind']=='knee' else 'arm_')+('A'if is_a else 'B')
        a,b=d['frame_indices'][0],d['frame_indices'][-1];key=e['event_id']
        windows.append((key,a,b))
        low=min(min(scores[j][a:b+1])for j in d['joint_indices'])
        risk=cumulative[track]
        def blocked(lo,hi):return risk[hi]!=(risk[lo-1] if lo else 0)
        flags=[]
        if blocked(a,b):flags.append('track_uncertain')
        if low<.45:flags.append('weak_joint')
        item=dict(track=track,first=a,last=b,min_score=low,flags=flags)
        if sig in previous:
            last,lo,hi,dir0=previous[sig];gap=a-hi
            assert gap>=0
            item['previous']=last
            item['gap']=gap
            if gap>2:item['link']='after_gap'
            elif blocked(lo,b):item['link']='uncertain'
            else:
                same=e['direction']==dir0
                item['link']=('continue'if same else 'reverse')if not gap else ('near_same'if same else 'near_reverse')
        previous[sig]=(key,a,b,e['direction']);meta[key]=item
    return meta,windows

def dense(r,p,features,audit=None):
    extra_meta=phases(features)
    events=r['events'];meta,windows=source_graph(events,p)
    phrases=[];per_track=defaultdict(list)
    for e in events:
        key=e['event_id'];m=meta[key]
        side=m['track'][-1]
        text=e['text'].removeprefix('另一侧').removeprefix('一侧').rstrip('。')
        phrases.append((m['first'],m['last'],key,side+text,m['flags']))
    for f in features:
        # Disputed measurements are kept in the evidence layer only.
        if f['status']=='review':continue
        m=extra_meta[f['event_id']]
        windows.append((f['event_id'],m['first'],m['last']))
        if audit and audit['event_id']==f['event_id']:
            assert audit['video_sha256']==r['video_sha256'] and audit['text']==f['text'] and (audit['first'],audit['last'])==(f['first'],f['last'])
            m['rgb_assessment']=audit['assessment']
        phrases.append((m['first'],m['last'],f['event_id'],f['text'],m.get('rgb_assessment')=='uncertain'))
    phrases.sort()
    for _,_,key,_,_ in phrases:
        track=meta[key]['track'] if key in meta else features[int(key[1:])]['track']
        per_track[track].append(key)
    lines=[f'[{a:02d}-{b:02d} {key}{"?" if risk else ""}] {text}'for a,b,key,text,risk in phrases]
    return dict(schema='ms4_dense_2d_v2',extra_meta=extra_meta,fps=16,frame_count=81,**r,source_meta=meta,
        extra=features,tracks=per_track,active_intervals=sweep(windows),ms_text='\n'.join(lines))
