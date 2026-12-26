"""Read the full MS4.2 event table. Anatomy refers to estimated pose tracks only."""
import itertools
import warnings
import numpy as np

EXTRA={
    'hip_rise':'The hips rise relative to the ankles',
    'hip_drop':'The hips lower relative to the ankles',
    'ankle_gap_increases':'The ankles move farther apart horizontally',
    'ankle_gap_decreases':'The ankles move closer together horizontally',
    'wrists_close':'The wrists draw closer horizontally',
    'wrists_open':'The wrists move apart horizontally',
    'wide':'The ankles are more than a torso length apart horizontally',
    'arms_low':'Both wrists are low beside the hips or below them',
    'hands_center':'Both wrists project near the center of the chest',
    'arms_v':'The arms open diagonally upward',
    'arms_high':'Both elbows and wrists are above shoulder height',
    'arms_out_hold':'Both arms extend to the sides near shoulder height',
    'lean_left':'The shoulder midpoint is screen-left of the hips',
    'lean_right':'The shoulder midpoint is screen-right of the hips',
    'leg_lift':'The {s} knee and ankle rise together',
    'leg_lower':'The {s} knee and ankle descend together',
    'knee_high':'The {s} knee reaches hip level or higher with the ankle above the other',
    'outstretched':'The {s} arm extends sideways with the wrist near shoulder level',
    'lateral_out':'The {s} ankle travels diagonally up toward screen-{d}',
    'lateral_return':'The {s} ankle returns inward and down from screen-{d}',
}
for code,side in [('A','right'),('B','left')]:
    EXTRA['arms_split_'+code]=f'The {side} wrist is above the shoulders while the other is well below'
    EXTRA['shoulders_tilt_'+code]=f'The {side} shoulder is higher'
    EXTRA['hips_tilt_'+code]=f'The {side} hip is higher'
for level in ('eyes','shoulders'):
    for move in ('up','down'):
        EXTRA[f'cross_{level}_{move}']='The {s} wrist passes '+move+' through the level of the '+level


def english(row):
    if row['fps']!=16 or row['frame_count']!=81:
        raise ValueError('Require normalized MS4.2 data at 16 fps')
    events=[]
    for e in row['events']+row['extra']:
        k=e['event_id']
        kind=e['kind']
        if 'support' in e:
            meta=row['source_meta'][k]
            s=e['support']['signal'].split('_')[0]
            inc=e['direction']>0
            if kind in ('elbow','knee'):
                text=f'The projected {s} {kind} angle '+('increases' if inc else 'decreases')
            elif kind in ('vertical','horizontal'):
                move=('lowers' if inc else 'rises') if kind=='vertical' else ('moves screen-right' if inc else 'moves screen-left')
                text=f'The {s} wrist {move} relative to its shoulder'
            else:
                raise ValueError('Unrecognized event '+kind)
        else:
            meta=e
            s='left' if e['track'].endswith('_B') else 'right'
            text=EXTRA[kind].format(s=s,d='left' if '画面左' in e['text'] else 'right')
        events.append(dict(id=k,f=[meta['first'],meta['last']],text=text+'.',
                           flags=meta.get('flags',[]),score=meta.get('min_score')))
    return sorted(events,key=lambda e:(e['f'],e['id']))


def runs(mask):
    for on,items in itertools.groupby(range(81),key=lambda i:bool(mask[i])):
        seq=list(items)
        if on and len(seq)>1:
            yield seq[0],seq[-1]


def analyze(p):
    xy=p['xy'].astype(float)
    xy[~p['valid'].astype(bool) | (p['score']<.30)]=np.nan
    x,y=xy.transpose(2,1,0)
    with warnings.catch_warnings(),np.errstate(invalid='ignore',divide='ignore'):
        warnings.simplefilter('ignore',RuntimeWarning)
        return _hints(x,y),xy


def _hints(x,y):
    length=np.nanmedian(np.hypot(x[2]-x[8],y[2]-y[8]))
    scale=np.clip(length,110,450) if np.isfinite(length) else 250
    cues=[]
    def cue(a,b,name,region,peak=None):
        cues.append(dict(f=[a,b],region=region,signal=name,peak=peak))
    for hip,k,ank,opp,toe,heel in [(8,9,10,13,22,23),(11,12,13,10,19,20)]:
        def side(a,b):
            dx=x[ank,a:b+1]-x[opp,a:b+1]
            if np.all(dx>.055*scale):return 'screen-right'
            if np.all(dx<-.055*scale):return 'screen-left'
            return 'one'
        up=(y[heel]-y[toe])/scale
        for a,b in runs(up>.02):
            if b-a<=11 and np.nanmax(up[a:b+1])>.045:
                cue(a,b,side(a,b)+' toe projects above heel','feet')
        gap=(y[opp]-y[ank])/scale
        for a,b in runs(gap>.43):
            if b-a<16:
                cue(a,b,side(a,b)+' ankle higher than opposite ankle','legs',a+int(np.argmax(gap[a:b+1])))
        u=np.stack([x[k]-x[hip],y[k]-y[hip]])
        v=np.stack([x[k]-x[ank],y[k]-y[ank]])
        ang=np.degrees(np.arccos(((u*v).sum(axis=0)/np.linalg.norm(u,axis=0)/np.linalg.norm(v,axis=0)).clip(-1,1)))
        win=np.lib.stride_tricks.sliding_window_view(np.pad(ang,1,constant_values=np.nan),3)
        ang=np.where(np.isfinite(ang),np.nanmedian(win,axis=1),np.nan)
        for a,b in runs(ang<160):
            if a<2 or b-a>12:continue
            peak=a+int(np.argmin(ang[a:b+1]))
            if np.nanmax(ang[max(0,a-6):a])-ang[peak]>=12:
                cue(a,b,side(a,b)+' projected knee angle decreases','legs',peak)
    d=np.hypot(x[4]-x[7],y[4]-y[7])/scale
    for a,b in runs((d<.42)&(np.maximum(y[4],y[7])<y[0]-.15*scale)):
        cue(a,b,'small overhead wrist gap','hands')
    for a,b in runs((np.hypot(x[100]-x[121],y[100]-y[121])/scale)<.10):
        if b-a<10:cue(a,b,'small projected index fingertip gap','hands')
    for a,b in runs(x[5]-x[2]<-.15*scale):
        if a>0 and b-a<22:cue(a,b,'shoulder order reverses','body')
    for a,b in runs(x[10]-x[13]>.035*scale):
        if 4<=b-a<24:cue(a,b,'ankle order reverses','legs')
    return sorted(cues,key=lambda e:e['f'])


def region(xy,a,b,k):
    joints={'hands':[4,7,99,100,104,120,121,125],'legs':list(range(8,14))+[19,22],
            'feet':[10,13,18,19,20,21,22,23],'body':list(range(14))+[19,22,100,121]}[k]
    sub=xy[a:b+1,joints]
    if not np.isfinite(sub).any():return (0,0,704,1280)
    x,y=np.nanmin(sub,axis=(0,1)).astype(int)-88
    w,h=np.nanmax(sub,axis=(0,1)).astype(int)+88
    box=max(0,int(x)),max(0,int(y)),min(704,int(w)),min(1280,int(h))
    if min(box[2]-box[0],box[3]-box[1])<90:return (0,0,704,1280)
    return box
