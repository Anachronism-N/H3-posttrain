"""Treat fine finger geometry as untrusted unless independent evidence supports it."""
import re
from . import editor, model, vision, phases

DETAIL = re.compile(r'\b(?:fingertips?|tips?|index|thumb|pinky|loop|gap|peak shape|aligned|overlap\w*)\b', re.I)
RELATION = re.compile(r'\b(?:gap|closed loop|continuous (?:vertical )?line|graphic|background|overlapping at|tips aligned|tips touching|no space)\b',re.I)

def neutral(folder,frames,s):
    a,b=s['f']
    prompt="""Inspect the full-width frame and adjacent frames at 16 fps. At F%d how many distinct
hands can you actually see? Check both edges, cropping and occlusion. Report just visible hand
locations and shapes. A single visible hand does not imply two. Do not infer any specific digit
without a clear outline. Do not infer contact or depth. Use screen coordinates and English.
Return JSON {"visible":"zero|one|two|unknown","fact":"one sentence","detail_clear":false}.
Set detail_clear true only when the shape of EACH hand can be identified without guessing."""%a
    def parse(o):
        if o['visible'] not in ('zero','one','two','unknown') or type(o['detail_clear'])!=bool:
            raise ValueError('Invalid visibility')
        vision.sentence(o['fact'])
        return o
    return model.ask(folder,'neutral32F'+str(a),prompt,vision.view(frames,a-1,b+1,width=560),parse)

def language(folder,events):
    q="""Edit each English dance cue for grammar only. Preserve the visible movement, side,
target, direction, starting pose, timing, finger shape, and order of every action. If clear,
copy the line exactly. Do not use other intervals to complete a cue. Do not add a finger,
contact, target, turn or body part. Return JSON {"lines":[[0,"..."],[1,"..."]]} with every
id in order. Retain screen-left and screen-right exactly. No comments or frame numbers.
"""+model.encode([[i,e['text']] for i,e in enumerate(events)])
    return model.ask(folder,'language32',q,validate=lambda r:editor.read_lines(r,len(events)),think=True)

def adds_detail(t,src):
    return bool(phases.digits(t)-phases.digits(src) or
        (DETAIL.search(t) and RELATION.search(t) and not RELATION.search(src)
         and re.search('hand|fist|finger|thumb|wrist',t,re.I)))

def paired_hands(row):
    """Two distinct wrists with consistent hand roots. A missing root cannot vote."""
    import numpy as np
    # 134-point layout: roots 92/113 and index tips 100/121.
    wrists=row[[7,4]]
    roots=row[[92,113]]
    tips=row[[100,121]]
    if not np.isfinite([wrists,roots,tips]).all():
        return False
    if (np.min(wrists[:,0])<18 or np.max(wrists[:,0])>686
            or np.linalg.norm(wrists[0]-wrists[1])<12):
        return False
    lengths=np.linalg.norm(tips-roots,axis=1)
    return bool(np.all(lengths>8) and
                np.all(np.linalg.norm(roots-wrists,axis=1)<.32*lengths+12))

def restrict_flow(source,proposal):
    """Accept function-word/punctuation fixes only. No reorder, negation or new fact."""
    def content(t):
        return [w for w in re.findall(r"[a-z0-9'-]+",t.lower()) if w not in ('the','a','an')]
    if content(source)!=content(proposal) or editor.flags(proposal):
        return source
    return proposal


def guarded_still(folder,frames,xy,t):
    # Keep a neutral full-frame observation for audit, but do not put guesses back in prose.
    rec=dict(f=[t,t],region='hands',box=[0,0,704,1280],fact='unavailable')
    try:
        ans=neutral(folder,frames,rec)
    except (model.InspectionError,ValueError):
        return rec
    rec['observation']=ans
    if paired_hands(xy[t]) and ans['visible']=='two' and ans['detail_clear'] and not editor.flags(ans['fact']):
        rec['fact']=ans['fact']
    return rec
