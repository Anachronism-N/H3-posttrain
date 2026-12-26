"""Time-local motion evidence and constrained last-mile corrections at 16 fps."""
from collections import Counter
import re
import numpy as np
from . import editor, grounding, model, vision


SIDES = ('left', 'right')
DIGITS = re.compile(r'\b(?:thumbs?|index|pinky|middle finger|ring finger|v[- ]sign|ok sign)\b', re.I)
SUBJECT = re.compile(r'\bscreen-(left|right) (?:upper )?(arm|hand|wrist|fist|leg|foot|knee|elbow|shoulder|toe|heel)\b', re.I)
HEIGHT = re.compile(r'\b(?:raise|lift|lower|drop|raising|lifting|lowering|dropping)\b', re.I)
HOLD = re.compile(r'\b(?:hold|keep|remain|stays?|maintain)\b', re.I)


def digits(t):
    return {x.lower().replace('thumbs','thumb').replace('-',' ') for x in DIGITS.findall(t)}


def subjects(t):
    return Counter((s.lower(), limb.lower()) for s, limb in SUBJECT.findall(t))


def axis_path(y, rel, scale, start, labels):
    """Require both camera and body coordinates to support each substantial excursion."""
    if not np.isfinite([y,rel]).all():
        return None
    delta = np.diff(rel)
    options = []
    for sign, label in zip((-1,1), labels):
        peak = int(np.argmax(sign*rel))
        if 0 < peak < len(rel)-1:
            prominences = [min(sign*(z[peak]-z[0]),sign*(z[peak]-z[-1]))/scale for z in (y,rel)]
            if min(prominences) >= .135 and max(prominences) >= .17:
                options.append((min(prominences), peak, label))
    if len(options)==1:
        _, index, label = options[0]
        return [label, start+index, labels[1-labels.index(label)]]
    if options:
        return None
    for sign, label in zip((-1,1), labels):
        if (min(sign*(v[-1]-v[0])/scale for v in (y,rel))>.18
                and min(delta*sign)>-.10*scale and np.min(np.diff(y)*sign)>-.12*scale):
            return [label]
    if np.ptp(rel)<.115*scale and np.ptp(y)<.15*scale:
        return ['level']
    return None


def evidence(xy, f):
    """Screen side at onset is fixed. A crossing wrist never changes the chain."""
    a,b = vision.interval(f)
    x = xy[a:b+1]
    sizes = np.linalg.norm(x[:,[2,5]]-x[:,[8,11]],axis=-1)
    valid = sizes[np.isfinite(sizes)]
    info = dict(f=f, arms={})
    if not valid.size or np.median(valid)<95 or b<=a:
        return info
    scale = float(np.median(valid))
    gap = x[:,5,0]-x[:,2,0]
    info['shoulder_order_stable'] = bool(np.all(gap*gap[0]>0) and np.min(abs(gap))>.33*scale)
    info['torso_px'] = round(scale,2)
    if not info['shoulder_order_stable']:
        return info
    for side,s in zip(SIDES, (2,5) if gap[0]>0 else (5,2)):
        chain = x[:,s:s+3]
        if not np.isfinite(chain).all() or np.max(np.linalg.norm(np.diff(chain,axis=0),axis=-1))>.72*scale:
            continue
        wrist = chain[:,2]
        rel = wrist-chain[:,0]
        if np.max(np.linalg.norm(np.diff(chain,axis=1),axis=-1))>1.18*scale:
            continue
        def path(i,labels):
            return axis_path(wrist[:,i],rel[:,i],scale,a,labels)
        # One pair per frame, preserving timestamps and multi-phase motion.
        info['arms'][side]=dict(wrist_xy=np.round(wrist,1).tolist(),
                               shoulder_relative_xy=np.round(rel,1).tolist(),
                               horizontal=path(0,('left','right')),vertical=path(1,('up','down')))
    return info


def candidates(e, review, english, info):
    t=e['text']
    marks=[]
    if e.get('needs_review'):
        marks.extend(e.get('grounding_risks',[]))
    if digits(t)-digits(review)-digits(english):
        marks.append('new digit')
    if (subjects(review)==subjects(english) and subjects(t)!=subjects(english)
            and subjects(t) and len(subjects(t))==len(subjects(english))
            and sorted(p for s,p in subjects(t))==sorted(p for s,p in subjects(english))):
        marks.append('subject side changed')
    for m in grounding.ARM.finditer(t):
        side=m[2].lower()
        arm=info['arms'].get(side,{})
        path=arm.get('vertical')
        if not path:
            continue
        direction='up' if m[1].lower().startswith(('rai','li')) else 'down'
        tail=t[m.end():].split('.')[0].lower()
        if re.match(' off ',tail) or re.search(r'\bthen\b',tail):
            continue
        if len(path)==3:
            marks.append('missing reversal')
        elif path[0] not in (direction,'level'):
            marks.append('opposite vertical')
        elif path==['level'] and (HOLD.search(english) or HOLD.search(review)):
            heights=np.array(arm['shoulder_relative_xy'])[:,1]/info['torso_px']
            if (direction=='up' and heights.max()<.08) or (direction=='down' and heights.min()>.58):
                marks.append('static to motion')
    if re.search(r'\b(?:hold|keep) both arms (?:extended )?(?:horizontally|at shoulder)',t,re.I):
        if any(arm['vertical'] in (['up'],['down']) for arm in info['arms'].values()):
            marks.append('hold vs travel')
    return list(dict.fromkeys(marks))


def inspect(folder, frames, e, info, marks):
    """Qwen sees the target frames, never any hand-written target or quality label."""
    a,b=info['f']
    prompt="""You check one English dance cue against consecutive 16 fps RGB frames. The FIRST frame
is the START state, not evidence of motion into that state. Trace the change up to the LAST
frame. The x axis goes right, y goes down. Screen side names are by shoulder at the START.
Joint paths in pixels are estimates and can fail on turns. Follow connected shoulder, elbow
and wrist, including the less active arm. Do not infer body facing from head direction.
The risk list is a question, not a verdict. First record visible start, change and end of
the disputed part. Distinguish a wrist going up from an elbow rising, motion from position,
a short dip and return from a single motion, a prop rotating from changing structure.
No depth, contacts, weight or identity behind occlusion. Unknown is allowed.
Then if a clear error exists, replace ONE minimal exact substring of the cue. Preserve
imperative English, all unrelated actions, timing and supported detail. No paraphrase for
style. Do not invent fingers, targets, directions, contacts or new actions. Remove a doubtful
detail only if it contradicts evidence. A held pose is not a new raise/lower/curl.
If a short reversal is missing, append only that return within the same phrase. If a side
cannot be tracked do not swap limbs. Keep screen-left/screen-right language.
Return JSON {"start":"...","change":"...","end":"...","decision":"keep|uncertain|fix",
"old":"unique verbatim quote including correct case and punctuation","new":"replacement"}.
Leave old and new empty unless fix. Never output a full paragraph or frame numbers in new.
""" + model.encode(dict(target=e['f'],cue=e['text'],risks=marks,tracks=info))
    def parse(ans):
        for key in ('start','change','end','old','new'):
            if not isinstance(ans[key],str) or len(ans[key])>650:
                raise ValueError('Short strings required')
        if ans['decision'] not in ('keep','uncertain','fix'):
            raise ValueError('Invalid decision')
        if ans['decision']=='fix' and (not ans['old'] or e['text'].count(ans['old'])!=1):
            raise ValueError('Quote a unique exact substring')
        return ans
    return model.ask(folder,'phase32F'+str(a),prompt,vision.view(frames,a,b,width=456),parse)
