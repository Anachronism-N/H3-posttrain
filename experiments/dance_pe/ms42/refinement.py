"""Detect short side leg extensions & returns. Separate raw observations from grouped interpretations."""
from collections import defaultdict
import numpy as np

def lateral(p):
    x=p[:,:,:2].astype(float);valid=p[:,:,3]>0
    hip=x[:,[8,11]].mean(1);sh=x[:,[2,5]].mean(1)
    L=np.maximum(np.linalg.norm(hip-sh,axis=1),1)
    ids=[2,5,8,9,10,11,12,13]
    ok=valid[:,ids].all(1)&(L>=55)&((hip[:,1]-sh[:,1])>.78*L)
    width=(x[:,5,0]-x[:,2,0])/L
    for t,j,k in [('A',10,13),('B',13,10)]:
        dh=(x[:,k,1]-x[:,j,1])/L
        dk=(x[:,k-1,1]-x[:,j-1,1])/L
        ax=(x[:,j,0]-hip[:,0])/L
        away=np.abs(ax)
        peak=ok&(away>.85)&(dh>.26)&(dk>.12)
        for m in (np.flatnonzero(peak[1:-1]&(away[1:-1]>=away[:-2])&(away[1:-1]>away[2:]))+1):
            m=int(m)
            if not peak[m-1]and not peak[m+1]:continue
            side=np.sign(ax[m])
            if (x[m,j-1,0]-hip[m,0])*side<.30*L[m]:continue
            lo=max(0,m-10);hi=min(80,m+10)
            for ascending in (True,False):
                order=range(m-3,lo-1,-1)if ascending else range(m+3,hi+1)
                n=next((i for i in order if abs(dh[i])<.15 and away[m]-away[i]>.36),None)
                if n is None:continue
                a,b=sorted([m,n]);sl=slice(a,b+1)
                if not ok[sl].all():continue
                if away[sl].max()>away[m]+.02:continue
                if abs(ax[m]-ax[n])<.76*np.abs(np.diff(ax[sl])).sum():continue
                if (x[m,j,0]-x[n,j,0])*side<.25*L[m]:continue
                flags=[]
                if (x[n,j,1]-x[m,j,1])<.18*L[m] or abs(x[n,k,1]-x[m,k,1])>.20*L[m]:flags.append('relative_only')
                if np.min(abs(width[sl]))<.3 or np.ptp(width[sl])>.26 or np.ptp(L[sl])>.2*L[m]:flags.append('view_change')
                if np.max(np.linalg.norm(np.diff(x[sl,j],axis=0),axis=1)/L[a:b])>.43:flags.append('jump')
                if np.min(np.linalg.norm(x[sl,j]-x[sl,k],axis=1)/L[sl])<.18:flags.append('ankle_overlap')
                if np.min(x[sl,j,0])<25 or np.max(x[sl,j,0])>679 or np.max(x[sl,j,1])>1238:flags.append('crop')
                s=p[sl][:,ids,2]
                if s.min()<.36 or np.mean(s.min(1)>=.47)<.70:flags.append('weak_joint')
                direction='右'if side>0 else '左'
                label=t+'侧脚踝向画面'+direction+'上方移出' if ascending else t+'侧脚踝从画面'+direction+'侧向内下方收回'
                yield dict(kind='lateral_out'if ascending else 'lateral_return',track='leg_'+t,first=a,last=b,
                    text=label,joints=ids,unit='torso_length',values=ax[sl].tolist(),height_difference=dh[sl].tolist(),
                    delta=float(ax[b]-ax[a]),min_score=float(s.min()),flags=flags,status='review'if flags else 'observed_2d')
def related(row):
    # Assemble only local links. Do not turn overlapping chains into a simultaneous clique.
    meta=row['source_meta'];by_signal=defaultdict(list); diagonal=[];bilateral=[]
    for e in row['events']:
        uid=e['event_id'];m=meta[uid];t=m['track'];kind=e['kind']
        for key,other in [('diagonal',(t,{'horizontal':'vertical','vertical':'horizontal'}.get(kind))),
                          ('bilateral',(t[:-1]+('B' if t.endswith('A')else 'A'),kind))]:
            if not other[1]:continue
            for prev in reversed(by_signal[other]):
                j=prev['event_id'];q=meta[j]
                if q['last']<=m['first']:break
                lo=m['first'];hi=min(m['last'],q['last'])
                if hi-lo<2 or hi-lo<.6*max(m['last']-lo,q['last']-q['first']):continue
                if m['flags']or q['flags']:continue
                if key=='diagonal':
                    v,h=(e,prev)if kind=='vertical'else(prev,e)
                    label=('up'if v['direction']<0 else 'down')+('_left'if h['direction']<0 else '_right')
                    diagonal.append([lo,hi,j,uid,label])
                else:
                    bilateral.append([lo,hi,j,uid,'same'if e['direction']==prev['direction']else 'opposite'])
        by_signal[t,kind].append(e)
    runs=[]
    for (t,kind),series in by_signal.items():
        seg=[]
        for e in series:
            u=e['event_id'];m=meta[u]
            if m.get('link') not in ('continue','reverse','near_same','near_reverse'):
                if len(seg)>1:runs.append(seg)
                seg=[]
            seg.append(u)
        if len(seg)>1:runs.append(seg)
    return dict(diagonal=diagonal,bilateral=bilateral,runs=runs)
