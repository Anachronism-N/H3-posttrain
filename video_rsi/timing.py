"""Dance timing probes. Inputs are seconds and OpenPose-order 2D tracks at 16 Hz."""
import numpy as np

CHANNELS = ('arm_stop','leg_stop','torso_stop','arm_turn','leg_turn','torso_turn',
            'arm_speed','leg_speed','torso_speed','hip_low')
BASE = dict(weights=[1,1,1,0,0,0,0,0,0,0], lag=0, radius=0)


def tracks(xy, score, valid):
    xy = np.array(xy, dtype=float, copy=True)[:, :14]
    ok = (score[:, :14] >= .35) & valid[:, :14].astype(bool) & np.isfinite(xy).all(2)
    if xy.shape != (81,14,2) or ok.shape != (81,14):
        raise ValueError('Use the first 81 frames at 16 fps, DWPose OpenPose layout')
    torso = [2,5,8,11]
    core = ok[:,torso].all(1)
    if core.mean() < .65:
        return None
    scale = np.median(np.linalg.norm((xy[core,2]+xy[core,5]-xy[core,8]-xy[core,11])/2,axis=1))
    if not np.isfinite(scale) or scale <= 0:
        return None
    x = np.arange(81)
    for k in range(14):
        for d in range(2):
            v = ok[:,k]
            xy[:,k,d] = np.interp(x,x[v],xy[v,k,d]) if v.any() else 0
    xy /= scale
    center = (xy[:,8]+xy[:,11])/2
    xy[:,[3,4,6,7,9,10,12,13]] -= center[:,None]
    ok &= core[:,None]
    delta = np.linalg.norm(np.diff(xy,axis=0),axis=2)
    if np.median(np.max(np.where(ok[1:,2:] & ok[:-1,2:], delta[:,2:],0),axis=1)) < .012:
        return None
    clean = ok.copy()
    clean[1:] &= delta < .7
    clean[:-1] &= delta < .7
    live = np.logical_and.reduce([np.roll(clean,i,axis=0) for i in (-2,-1,0,1,2)])
    live[:2] = live[-2:] = False
    if live[:,2:].mean() < .48:
        return None
    prev = (xy - np.roll(xy,2,axis=0)) / 2
    after = (np.roll(xy,-2,axis=0) - xy) / 2
    speed = np.linalg.norm((prev+after)/2,axis=2)
    turn = np.linalg.norm(after-prev,axis=2)
    groups = [[3,4,6,7],[9,10,12,13],torso]
    curves = []
    for values in [-speed, turn, speed]:
        for group in groups:
            w = live[:,group]
            a = (w * values[:,group]).sum(1) / w.sum(1).clip(1)
            curves.append(standard(a,w.sum(1)>=2))
    curves.append(standard(center[:,1],live[:,torso].all(1)))
    return np.stack(curves,axis=-1)


def standard(a, mask):
    if mask.sum() < 32:
        return np.zeros_like(a)
    c = a[mask]
    return np.where(mask, np.clip((a-c.mean())/max(c.std(),.003),-2,2),0)


def contrasts(curves, beats):
    """Each central beat vs mean of adjacent offbeats. Equal sample counts, no padding."""
    b = np.array(beats, dtype=float) * 16
    if not np.isfinite(b).all() or not np.all(np.diff(b)>0):
        raise ValueError('Beat timestamps must increase')
    mid = (b[1:]+b[:-1])/2
    keep = (mid[:-1]>=6) & (mid[1:]<=74)
    if keep.sum() < 2:
        return None
    def read(ts):
        t = ts[keep,None] + np.arange(-4,5)
        i = t.astype(int)
        return (curves[i]+(curves[i+1]-curves[i])*(t-i)[...,None]).mean(0)
    return read(b[1:-1]) - (read(mid[:-1])+read(mid[1:]))/2


def metric(features, policy):
    w = np.asarray(policy['weights'],dtype=float)
    i = 4+policy['lag']
    r = policy['radius']
    if (w.shape != (10,) or not np.isfinite(w).all() or w.min()<0 or w.sum()<=0
            or type(i)!=int or abs(i-4)>2 or type(r)!=int or r not in (0,1,2)):
        raise ValueError('Invalid timing policy')
    return features[...,i-r:i+r+1,:].mean(-2) @ (w/w.sum())
