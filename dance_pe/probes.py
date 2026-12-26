"""Ask visually answerable, local questions. Pose chooses where to look but is withheld."""
from .model import ask,InspectionError
from .motion import region
from .vision import view,sentence

QUESTIONS={
 'body':"""Which way does the torso face? Where is each visible hand relative to hips, shoulders and head?
Check elbows versus hands. Describe any turn, and whether the hand on a bent arm rises or stays low.""",
 'feet':"""Describe toe vs heel level and visible changes on each side. Does either shoe tilt, remain flat,
or disappear? Which one? Do not assume a step or ground contact.""",
 'legs':"""For each knee state its position and flexion before, during and after the target. Identify
a lift, a bend, a return, a hold or no movement. Separate a forward knee raise from a heel curling behind.
Describe any overlap of legs.""",
 'hands':"""Check wrists and fingers. Are they apart, close or crossing? Describe the hand shapes and
fingertip directions at the closest approach. Do not infer physical contact, palm facing or front/back
order from overlap. Do not infer a symbolic gesture from a hand gap."""}


def targets(hints):
    for h in hints:
        a,b=h['f']
        k=h['region']
        if k=='legs':
            if 'ankle order' in h['signal'] or h['peak'] is None:
                continue
            if 'knee angle' in h['signal'] and not any(t!=h and t['signal']==h['signal'] and
                    abs(t['peak']-h['peak'])<=10 for t in hints):
                continue
        if k=='hands' and 'index' in h['signal'] and any(
                'overhead' in t['signal'] and t['f'][0]<=a<=t['f'][1] for t in hints):
            continue
        yield h


def probe(frames,folder,xy,hints):
    results=[]
    for h in targets(hints):
        a,b=h['f']
        k=h['region']
        lo=max(0,a-2)
        hi=min(b+2,80)
        box=region(xy,lo,hi,k)
        width=max(210,min(530,round(680*(box[2]-box[0])/(box[3]-box[1]))))
        prompt=f"""Describe only the actual motion at F{a} to F{b} compared with neighboring frames at
16 fps. The same crop is applied throughout. Use screen-left and screen-right only. Give one short
English statement summarizing the most discriminating visible fact. If unclear, say 'unclear'.
Return {{"fact":"..."}}. """+QUESTIONS[k]
        try:
            fact=ask(folder,f'focus-{k}-{a}-{b}',prompt,view(frames,lo,hi,box,width),
                 lambda r:sentence(r['fact']))
        except InspectionError:
            fact='unavailable'
        results.append(dict(f=[a,b],region=k,fact=fact,box=box))
    return results


def stills(frames,folder,xy,hints,guarded=False):
    # Resolve projection ambiguities with a single full-resolution frame, no pose prompt.
    import numpy as np
    observations=[]
    for h in hints:
        a,b=h['f']
        if 'overhead' in h['signal']:
            k='hands'
            t=(a+b)//2
            task="""Describe the shape and direction of both sets of fingers. Are the wrists
apart or crossed? Are the fingertips angled toward one another or apart? Avoid claims of contact,
depth ordering or palms unless you can identify the visible hand surface."""
        elif 'shoulder order' in h['signal']:
            k='body'
            t=(a+b)//2
            task="""Is the front, side or back of the torso visible? Independently locate each
visible hand relative to waist, chest and head, distinguish the wrist from a raised elbow.
Do not assign an invisible hand a location."""
        elif 'index' in h['signal'] and not np.isfinite(xy[:,9]).any():
            k='hands'
            t=b
            task="""What is the visible shape of the two index fingers? Are their tips separated by
a visible gap, visually aligned or overlapping? No claim of actual touch or pressure."""
        else:
            continue
        if guarded and k=='hands':
            from .detail_guard import guarded_still
            observations.append(guarded_still(folder,frames,xy,t))
            continue
        box=region(xy,t,t,k)
        q='One dance still. '+task+' Use screen coordinates. Return {"fact":"short English description"}.'
        try:
            fact=ask(folder,'still-'+str(t),q,view(frames,t,t,box,490),lambda r:sentence(r['fact']))
        except InspectionError:
            fact='unavailable'
        observations.append(dict(f=[t,t],region=k,fact=fact,box=box))
    return observations


def reobserve(frames,folder,xy,hints,events,stills):
    """Replace the *input* for a failed line, so a contaminated draft cannot prime its retry."""
    from .editor import flags
    import numpy as np
    ambiguous=[]
    for h in hints:
        if h['region']!='body':continue
        a,b=h['f']
        delta=np.linalg.norm(xy[a:b+1,4]-xy[a:b+1,7],axis=-1)
        if np.sum(delta<20)>=2 or np.mean(~np.isfinite(delta))>.5:
            ambiguous.append([a,b])
    out=[]
    for e in events:
        a,b=e['f']
        unstable=any(a<=end and b>=start for start,end in ambiguous)
        if not unstable and not flags(e['text']):
            out.append(e)
            continue
        if not unstable:
            q="""Repair this caption only by omitting unsupported contact, weight and palm claims.
Keep other directions, paths and positions unchanged. Do not infer any additional gestures.
Describe the visible pose in clear English imperatives. Never use weight or weight-shift.
Return {"text":"corrected instruction"}. """+e['text']
            def minimal(x):
                text=sentence(x['text'])
                if flags(text):raise ValueError('Omit inference entirely, including the word weight')
                return text
            try:
                t=ask(folder,'omit-'+str(a),q,validate=minimal)
                out.append(dict(f=e['f'],text=t,reason='wording risk'))
            except ValueError:
                out.append(dict(e,unresolved=True))
            continue
        q=f"""Independently write one English imperative dance direction for frames F{a} to F{b}
inclusive. The adjacent frames only give context. State only what can be seen. Identify concrete
positions of visible arms, feet, the direction of the turn, and hand shapes. A high elbow can have
a low wrist. When only one hand is visible, omit the other. Never put an invisible hand on the body.
Do not guess whether a hand is behind the back. Do not assign sides to a leg hidden by clothing.
Use screen-left or screen-right for positions. No claim about physical contact, palm orientation,
force, depth order or balance. Do not use the words weight, touch, planted, clasp, press or grip.
No references to the images. Return {{"text":"one precise instruction"}}."""
        near=[r['fact']for r in stills if r['region']=='body' and a<=r['f'][0]<=b]
        q+=" Use 'viewer' for orientation. Never mention camera, clothing or footwear. Track the visible bent elbow and the wrist beneath it. Do not assume a high elbow means a raised hand."
        if near:q+=' A separate close-up inside this window reports '+str(near)+'. Retain visible torso orientation and hand level when confirmed.'
        def validate(r):
            t=sentence(r['text'])
            if flags(t) or any(w in t.lower() for w in ['sock','garment','skirt']):
                raise ValueError('Use viewer for orientation and only screen-left or screen-right labels. No camera or clothing.')
            if near and 'back of the torso' in near[0].lower() and not any(w in t.lower() for w in ('back','away')):
                raise ValueError('Specify which way the torso faces')
            return t
        try:
            t=ask(folder,'redo-'+str(a),q,view(frames,a-1,b+1,width=510),validate,True)
            out.append(dict(f=e['f'],text=t,reason='wrist ambiguity' if unstable else 'wording risk'))
        except (InspectionError,ValueError):
            out.append(dict(e,unresolved=True))
    return out
