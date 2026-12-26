"""Opt-in verification pass. Keep blind visual evidence independent of the text editor."""
import re
from . import model, phases, vision, editor, grounding

def observe(folder,frames,f):
    a,b=f
    q="""You are a motion annotator. Inspect the numbered 16 fps frames without captions.
Only report what changes WITHIN F%d through F%d, inclusive. Adjacent frames are context only.
At the first target frame identify the two shoulders in screen coordinates. Follow each
shoulder -> elbow -> hand. Screen-left names the shoulder that STARTS on the viewer's left,
even if the wrist crosses. On a turn or occlusion use 'unknown' rather than guessing identity.
For each hand state start height and location, travel with any reversal, then final height
and location, relative to head, shoulder, chest or waist. Report a held hand as held, not raised.
Describe torso facing from the chest separately from head gaze. Report visible hand shapes,
and whether a prop rotates or physically changes size. Distinguish toe lifted from heel lifted.
Return JSON with six short English strings: left, right, torso, feet, details, unclear.
Use unknown for doubtful details. No inferred depth or contact."""%(a,b)
    def parse(o):
        if any(not isinstance(o[k],str) for k in ('left','right','torso','feet','details','unclear')):
            raise ValueError('Expected six strings')
        return o
    return model.ask(folder,'trace32F'+str(a),q,vision.view(frames,a-1,b+1,width=406),parse)

def revise(folder,frames,e,obs,info):
    a,b=e['f']
    paths={s:{k:v[k] for k in ('horizontal','vertical')} for s,v in info['arms'].items()}
    q="""Audit one English dance instruction against target frames only, in order at 16 fps.
A separate visual observer may be wrong. Use only errors that you directly confirm.
Track arms by shoulder at the first frame, not hand location. Use screen-relative sides.
A path with a number indicates a reversal at that frame. A null or missing path is unknown.
An already high hand is not a raise. Compare positions at the first and last frames and note
intermediate peaks. Check for reversed travel, an omitted return, a turn of the head mistaken
for torso facing, or an already open fan rotating. Do not guess palm facing or depth.
If there is a clear error, correct the smallest possible SINGLE contiguous span in the original.
If identity or target is contradicted but cannot be reliably replaced, keep the visible movement
using one arm / the other arm or a direction-neutral phrase. Preserve ALL other details verbatim.
No style edits. Do not add a new action, contact, shape or body part. No invented targets.
Use grammatical imperative English after splicing. Otherwise keep or mark uncertain.
Return JSON {"decision":"fix|keep|uncertain","old":"exact unique substring or empty",
"new":"replacement or empty","reason":"brief visual evidence"}. Do not quote a whole
sentence when only one clause is wrong.
"""+model.encode(dict(f=e['f'],cue=e['text'],paths=paths,independent=obs))
    def parse(o):
        if o['decision'] not in ('keep','uncertain','fix') or not all(isinstance(o[k],str) for k in ('old','new','reason')):
            raise ValueError('Invalid edit')
        if o['decision']=='fix' and (not o['old'] or e['text'].count(o['old'])!=1):
            raise ValueError('Use unique exact substring')
        return o
    return model.ask(folder,'splice32F'+str(a),q,vision.view(frames,a,b,width=380),parse)
