"""Limit claims about surfaces, framing and vertical endpoints without dropping entire events."""
import re
import warnings
import numpy as np
from .model import ask,encode,save
from .editor import flags
from .vision import sentence


def risks(t,xy,a,b):
    reasons=[]
    def has(p):
        return re.search(p,t,re.I)
    if has(r'\b(plant\w*|grounded|flat(?:ten\w*)?|floor|ground|support\w*|ball[s]? of (?:the |both )?|weight)\b') and has(r'foot|feet|heel|toe|leg|stance|knee'):
        reasons.append('omit foot-floor contact, sole, pressure or flatness; preserve visible foot motion and leg posture')
    if has(r'\b(skirt|hem|sleeves?|scarf|dress|fabric|clothing|garment|sock\w*)\b'):
        reasons.append('omit clothing; keep visible movements')
    if has('toe tilt') and not has('upward|toes? up'):
        reasons.append('do not infer toe angle; retain the lift and return')
    if has(r'\b(?:foot|heel|toe|toes)\b.*\bbehind\b|\bbehind\b.*\b(?:toe|heel|foot)\b'):
        if np.mean(np.isfinite(xy[a:b+1,[19,20,22,23],1]))<.75:
            reasons.append('unclear feet; avoid a side assignment or toe shape for a concealed leg')
    if has('waist|hip') and np.mean(np.isfinite(xy[:,[10,13],1]))<.1:
        reasons.append('lower body out of view; omit waist or hip endpoint, preserve direction')
    if has(r'\b(?:both )?hands? (?:up |down )?to shoulder (level|height)') and not has('screen-left hand|screen-right hand'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            scale=np.nanmedian(np.linalg.norm(xy[:,2]-xy[:,8],axis=1))
            rel=xy[a:b+1,[4,7],1]-xy[a:b+1,[2,5],1]
            if np.isfinite(rel).all() and np.min(abs(rel))>.18*scale and np.all(rel*rel[0]>0):
                reasons.append('no reliable shoulder endpoint; preserve the path and omit exact height')
    return reasons


def limit(folder,events,xy):
    cases=[]
    for j,e in enumerate(events):
        reasons=risks(e['text'],xy,*e['f'])
        if reasons:cases.append(dict(id=j,source=e['text'],remove=reasons))
    save(folder/'limits.json',cases)
    if not cases:return events
    prompt="""English copy-editing task. Delete the unsupported attribute named under remove.
Do not add any action, destination or claim. Preserve every other part of the source, especially
side, action order, repeated bends, toe lifts, heel motion, hands and concurrent motion.
For example retain a wide stance without asserting that the feet are flat. For a foot returning to
the floor, keep the lowering action without asserting contact. If the whole clause concerns contact,
describe its visible position or movement conservatively. Only use screen-left or screen-right.
Use one natural imperative instruction, no notes. Never use floor, ground, plant, weight, planted,
flat, balance, clothing words, grasp, touch or pressure. Do not change which foot moves.
Return {"lines":[[id,"edited direction"]]} with all the provided ids in order."""
    result=[e.copy() for e in events]
    for start in range(0,len(cases),10):
        subset=cases[start:start+10]
        def parse(r):
            if [j for j,t in r['lines']]!=[c['id'] for c in subset]:
                raise ValueError('Preserve every supplied id in order')
            return [(i,sentence(t))for i,t in r['lines']]
        try:
            edits=ask(folder,'limit'+str(start),prompt+encode(subset),validate=parse)
        except ValueError:
            for item in subset:result[item['id']]['unresolved']=True
            continue
        for i,t in edits:
            e=result[i]
            src=e['text'].lower()
            protected=('heart','knee','behind the head','overhead','ankle','cross','fingertip')
            lost=any(w in src and w not in t.lower() for w in protected)
            added=any(w not in src and w in t.lower() for w in ('screen-left','screen-right','jump','kick','fist','spin'))
            if lost or added or flags(t) or risks(t,xy,*e['f']):
                e['unresolved']=True
            else:
                e.update(text=t,limited=True)
    return result


def last_pass(folder,events,xy):
    """Short corrective requests. Use exact flags for residual failures, never replace a whole clip."""
    tagged=[]
    for j,e in enumerate(events):
        a,b=e['f']
        t=e['text']
        rules=[]
        # Do not convert an unseen ankle into a precise side and toe direction.
        hidden=(np.mean(np.isfinite(xy[a:b+1,[10,13,19,22],0]))<.7 or
                np.nan_to_num(np.abs(xy[a:b+1,10,0]-xy[a:b+1,13,0]),nan=0).mean()<48)
        if hidden and re.search(r'\b(leg|foot|heel|knee|toe)s?\b',t,re.I) and re.search(r'behind|skirt',t,re.I):
            rules.append('The lower leg is obscured. Use one leg or one knee, no side, toe angle or foot claim. Preserve the visible bend and arm motions.')
        if not np.isfinite(xy[:,10]).any() and re.search('waist|hip',t,re.I):
            rules.append('The waist is out of frame. Delete all mention of waist or hip level. Keep the downward path.')
        if e.get('unresolved'):
            rules+=risks(t,xy,a,b)
        if rules:tagged.append([j,t,rules])
    if not tagged:return events
    save(folder/'attribute_checks.json',tagged)
    for start in range(0,len(tagged),4):
        group=tagged[start:start+4]
        q="""Each item is [id,instruction,attributes to omit]. Revise each English instruction.
Keep original action verbs, sides and paths except those explicitly marked to omit.
Delete unverifiable words and fix grammar. Do not introduce a different gesture or movement.
The following words must be absent in your output: ground, floor, flat, planted, ball of, balls of,
toe tilt, skirt, scarf, pressed, pressure, weight. When omitting foot angle, preserve any stepping.
An arm direction must still be present if the original described it.
Return only {"lines":[[id,"new instruction"]]} with the supplied ids. """+encode(group)
        def read(r):
            if [i for i,t in r['lines']]!=[x[0] for x in group]:
                raise ValueError('Use given ids')
            rows=[]
            for (j,t),(_,source,rules) in zip(r['lines'],group):
                t=sentence(t)
                if flags(t) or re.search(r'\b(ground|floor|flat|plant\w*|balls? of|toe tilt|skirt|scarf|weight)\b',t,re.I):
                    raise ValueError(f'Line {j} still contains disallowed physical or garment words')
                if any('waist is out' in x for x in rules) and re.search('waist|hip',t,re.I):
                    raise ValueError(f'Line {j} remove destination after downward')
                if any('obscured' in x for x in rules) and re.search(r'(screen-)?(left|right) (foot|leg|knee)|\btoe\w*',t,re.I):
                    raise ValueError(f'Line {j} use one leg without a side or toe claim')
                rows.append((j,t))
            return rows
        try:
            changes=ask(folder,'minimal'+str(start),q,validate=read)
        except ValueError:
            for j,_,_ in group:events[j]['unresolved']=True
            continue
        for j,t in changes:
            src=events[j]['text'].lower()
            if any(w in src and w not in t.lower() for w in ['heart','cross','overhead','behind the head','index','fingertip']):
                events[j]['unresolved']=True
                continue
            events[j].update(text=t,limited=True,unresolved=False)
    return events


def recover(folder,events,frames):
    from .vision import view
    from .model import InspectionError
    for e in events:
        if not e.get('unresolved'):continue
        a,b=e['f']
        prompt=f"""Describe only the key visible pose or movement within F{a}..F{b}.
The numbered frames just before and after provide context to tell directions apart.
Describe clearly visible arm positions and the leg path jointly in one short English imperative
dance instruction. If knees or ankles overlap avoid assigning which one is behind or touching
the floor. Omit heel, toe and finger detail unless unmistakable. No guesses about pressure, weight,
floor contact, palm facing or relative depth. Screen-left and screen-right are viewer directions.
Do not mention the camera, frames or clothing. Return {{"text":"..."}}."""
        def validate(r):
            t=sentence(r['text'])
            if flags(t) or re.search(r'\b(ground|floor|flat|plant\w*|contact|clasp|press|weight)\b',t,re.I):
                raise ValueError('Only visible positions. Use screen-side names. Omit ground contact.')
            return t
        try:
            t=ask(folder,'recover'+str(a),prompt,view(frames,a-2,b+2,width=445),validate,True)
        except (ValueError,InspectionError):
            continue
        e.update(text=t,reason='residual uncertainty',unresolved=False,limited=True)
    return events


def foot_review_flags(event, notes):
    """Surface contradictory lift descriptions without treating any view as ground truth."""
    a,b=event['f']
    t=event['text'].lower()
    if not re.search(r'\b(?:foot|heel|toes?|feet)\b',t):
        return []
    out=[]
    if b-a<5 and (re.search(r'\b(?:twice|repeatedly|another|repeat\w*)\b',t)
                  or len(re.findall(r'\b(?:lift|raise) (?:the )?(?:screen-(?:left|right) |one |rear )?(?:foot|heel|toes?|it)\b',t))>=2):
        out.append('verify rapid foot repetitions')
    def sides(text):
        s=text.lower()
        up=r'(?:lift|rais|ris|elevat)\w*'
        limb=r'screen-(left|right) (?:foot|heel|toes?)\b'
        return set(re.findall(up+r' (?:the )?'+limb,s)+
                   re.findall(limb+r' (?:is |was )?'+up,s))
    final=sides(t)
    if len(final)==1:
        for r in notes:
            if r['f'][0]>b or r['f'][1]<a:
                continue
            seen=sides(r['text'])
            if len(seen)==1 and seen!=final:
                out.append('verify foot side against independent view')
                break
    return out
