"""Local English and visual corrections with source-preserving fallbacks."""
import re
import numpy as np
from .model import ask, encode, save, InspectionError
from .vision import view, sentence
from .editor import flags

BACK=r'\bbehind (?:the |your |her |his )?(?:lower )?back\b'
CROSS=r'\b(?:cross(?:ing|ed)? (?:the |your |both )?wrists|wrists (?:cross\w*|in an x))\b'
def additions(old,new):
    return [k for k,pattern in [('behind back',BACK),('wrist cross',CROSS)]
            if re.search(pattern,new,re.I) and not re.search(pattern,old,re.I)]

def sides(t):
    return re.findall(r'screen-(left|right) (?:bent |raised |extended )?(arm|hand|foot|leg|heel|knee|wrist|fist|elbow)\b',t.lower())

def clean_guard(old,t):
    return not additions(old,t) and sides(old)==sides(t) and not flags(t)

CLEAN="""Edit ONLY the flagged language in each English dance command. Preserve every concurrent
action, repetition, body part, exact location, screen side, direction and hand shape, in order.
If contact is uncertain describe proximity at the ORIGINAL position. Remove pressure, grip,
physical contact, palm orientation, depth ordering or weight assertions, without substituting
any different movement. Closeness alone implies neither crossed wrists nor a new position.
Do not add destinations. Do not introduce any screen side or change existing screen labels.
Use an imperative. Omit mentions of observation, frames, clothing, ground, floor and physical contact.
Return {"lines":[[id,"English instruction"]]} in supplied order using the given ids. """

def tidy(folder,items,stage):
    """One attempt per batch, never silently replace a motion to remove a forbidden phrase."""
    from .editor import read_lines
    lines=[t for t,_ in items]
    if not items:return []
    data=[[i,t,r] for i,(t,r) in enumerate(items)]
    def parse(x):
        return read_lines(x,len(items))
    try:
        prop=ask(folder,stage,CLEAN+encode(data),validate=parse)
    except (ValueError,InspectionError):
        return lines
    return [t if clean_guard(o,t) else o for o,t in zip(lines,prop,strict=True)]

def prepare(folder,events,raw,review,pre):
    out=[e.copy() for e in events]
    jobs=[]
    for i,(e,src,r,p) in enumerate(zip(out,raw,review,pre,strict=True)):
        if not e['f']==r['f']==p['f']:raise ValueError('Fidelity input clock mismatch')
        hazards=additions(src,e['text'])
        if hazards and additions(r['text'],e['text']):
            jobs.append((i,src,'remove inferred physical contact only'))
        elif e.get('reason')=='residual uncertainty' or e.get('unresolved'):
            jobs.append((i,p['text'],'remove unsupported contact or inference only'))
    for start in range(0,len(jobs),10):
        group=jobs[start:start+10]
        clean=tidy(folder,[(s,why)for _,s,why in group],'tidy'+str(start))
        for (i,s,why),t in zip(group,clean):
            out[i].update(text=t,correction=why,unresolved=bool(flags(t)))
    residual=[i for i,_,_ in jobs if flags(out[i]['text']) or re.search(
        r'\b(weight|ground|floor|flat|plant(?:ed)?|balls? of|toe tilt)\b',out[i]['text'],re.I)]
    for j in range(0,len(residual),8):
        group=residual[j:j+8]
        src=[(out[i]['text'],'Remove forbidden contact, palm facing and depth. No floor, flat, ground, ball of foot, pressure, weight or touch. Keep the motion.')for i in group]
        revised=tidy(folder,src,'safe'+str(j))
        for i,t in zip(group,revised):
            out[i].update(text=t,unresolved=bool(flags(t)))
    return out

def trace(xy,a,b):
    """Wrist paths named by their shoulder at interval start. Never infer depth."""
    data=[]
    for s in [2,5]:
        j=7-s
        dx=xy[a,s,0]-xy[a,j,0]
        if not np.isfinite(dx) or abs(dx)<50:continue
        sub=xy[a:b+1,s:s+3]
        if not np.isfinite(sub).all():continue
        if len(sub)>1 and np.max(np.linalg.norm(np.diff(sub,axis=0),axis=-1))>205:continue
        def point(v):return [int(round(q)) for q in v]
        data.append(['left' if dx<0 else 'right',point(sub[0,0]),point(sub[0,2]),point(sub[-1,2])])
    return data

def apply_patch(source,fix):
    old,new=fix['old'],fix['new']
    if not isinstance(old,str) or not old or source.count(old)!=1 or not isinstance(new,str):
        raise ValueError('ambiguous span')
    t=sentence(source.replace(old,new,1))
    if not re.search(r'[a-zA-Z]',t) or re.search(r'\s+[.,]|[.,]{2,}',t):raise ValueError('broken join')
    if not fix.get('evidence') or flags(t) or additions(source,t):raise ValueError('unverified detail')
    if len(t.split())<.58*len(source.split()) or len(t.split())>len(source.split())+9:
        raise ValueError('excessive edit')
    if re.search(r'\b(?:video|camera|frames?|appears|unclear|visible|cannot|instead|probably|possibly|unseen)\b',new,re.I):
        raise ValueError('meta')
    return t

def triggers(t,xy,a,b,reference):
    reasons=[]
    t=t.lower()
    def has(p):return bool(re.search(p,t))
    lengths=np.linalg.norm(xy[:,2]-xy[:,8],axis=1)
    scale=np.median(lengths[np.isfinite(lengths)]) if np.isfinite(lengths).any() else 240
    scale=max(float(scale),100.)
    if has(r'face away|facing away|back (?:faces|turned|to the viewer|toward)|turned.back|back.facing|turn (?:the |your )?back|back (?:is )?visible|back view'):
        reasons.append('Is the torso really back-facing? A face hidden by hands, hair or bowing does not imply a back view. Inspect chest, hips and shoulder continuity.')
    if has(r'profile|sideways|turn (?:the |your )?(?:body|torso|trunk)') and has('screen-'):
        if abs(xy[b,2,0]-xy[b,5,0])<.25*scale or has('profile'):
            reasons.append('Verify start vs end facing by chest, nose and shoulders. Check for a falsely extended trailing leg during a turn.')
    if has(r'\b(?:twice|repeatedly|three times|clap\w*)\b') and b-a<7:
        reasons.append('Count only full cycles with release and return inside target. Remove unsupported count or contact, retain motion.')
    if b-a<=2 and has(r'\bthen\b') and has(r'sweep|across|return|downward|overhead|raise it|back up'):
        reasons.append('Check for an impossible extra excursion and return in this short interval. Preserve genuine hand signs.')
    if has(r'heel (?:curls?|lifts?|kicks?) back|curl\w* (?:the )?(?:screen-\w+ )?heel (?:up |back)'):
        reasons.append('Check for front knee lift or kick vs heel curling behind. Omit depth if not certain.')
    if has(r'step\w* [^.]{0,34}(?:out|side|wider)') and abs(xy[b,10,0]-xy[b,13,0])<.23*scale:
        reasons.append('Ankles project together at endpoint. Check if there is actually a step outward or a held crossed stance.')
    if has('hand|arm|wrist|fist'):
        if has(r'hands? (?:down |at |to |at the |to the )*waist|hands? (?:to |at |near )?(?:the )?hips?') and all(
                xy[b,w,1]<xy[b,h,1]-.55*scale for w,h in [(4,8),(7,11)]):
            reasons.append('Both wrists project high above hips at endpoint. Verify whether hands actually reach waist.')
        if has(r'(?:in front of|across|at) (?:the |your )?face') and all(xy[b,w,1]<xy[b,0,1]-.31*scale for w in [4,7]):
            reasons.append('Both wrists project above face. Check overhead vs face and whether fingertips converge or diverge.')
        for s in (2,5):
            dx=xy[a,s,0]-xy[a,7-s,0]
            if not abs(dx)>.27*scale or not (xy[b,s,0]-xy[b,7-s,0])*dx>0:continue
            side='screen-left' if dx<0 else 'screen-right'
            arm=side+r' (?:hand|arm|fist|wrist)'
            w=s+2
            y0,y1=[(xy[i,w,1]-xy[i,s,1])/scale for i in (a,b)]
            if has(r'(?:rais|lift)\w* (?:the |your )?'+arm) and y1-y0>.2:
                reasons.append(f'{side} wrist tracked DOWN relative to shoulder. Verify descending vs rising.')
            if has(arm+r' (?:on|at|near|against|to) (?:the |your )?(?:upper )?chest') and y1>.58:
                reasons.append(f'{side} wrist ends LOW. Check which arm reaches chest vs extends down. Trace from shoulders.')
            if has(arm+r' (?:on|at|near|against|to) (?:the |your )?(?:hip|waist)') and y1<.22:
                reasons.append(f'{side} wrist ends HIGH. Check which hand actually rises vs rests near waist.')
            if has(arm) and has('forward reach|toward the viewer') and y1>.62:
                reasons.append(f'{side} wrist ends LOW. Verify which arm reaches forward by tracing from its shoulder.')
    if any((('left',p) in sides(reference) and ('right',p) not in sides(reference) and ('left',p) not in sides(t) and ('right',p) in sides(t)) or
           (('right',p) in sides(reference) and ('left',p) not in sides(reference) and ('right',p) not in sides(t) and ('left',p) in sides(t)) for p in ('arm','hand','fist','leg','knee')):
        reasons.append('Check changed side by tracking from shoulder or hip. Do not rename by destination.')
    return reasons

LOCAL="""Fact check ONE English choreography command. Consecutive numbered frames at 16 fps.
Only the target interval counts. Adjacent frames show context only. Check only the disputed attribute(s).
Screen-left means viewer left. Follow arms from starting shoulder via elbow even through crossing.
2D estimates [side, shoulder, first wrist, last wrist] use x right and y DOWN. They can be wrong.
Verify against RGB. Track the chest separately from gaze. No physical contact, weight, depth order,
palm direction, toe speculation, headwear or clothing. Do not improve style. Keep every unrelated
detail including simultaneous actions exactly. If correct return {"keep":true}. If wrong, quote
the smallest exact substring that needs changing and replace only that substring to form a grammatical
English dance instruction. If a claimed detail cannot be established, retain the visible action
and omit only that attribute. Never add unrelated movements or speculation.
Return {"evidence":"start and end observation","old":"exact span","new":"replacement span"}.
"""
def verify(folder,frames,xy,events,review):
    out=[e.copy() for e in events]
    log=[]
    for i,(e,r) in enumerate(zip(out,review,strict=True)):
        a,b=e['f']
        before=e['text']
        reasons=triggers(before,xy,a,b,r['text'])
        if not reasons:continue
        record=dict(f=e['f'],before=before,reasons=reasons)
        log.append(record)
        def parse(x):
            if x.get('keep') is True:return None
            if not all(isinstance(x[k],str)for k in ('old','new','evidence')):raise ValueError('Use strings')
            return x
        prompt=LOCAL+encode(dict(target=[a,b],check=reasons,tracks=trace(xy,a,b),command=before))
        try:
            fix=ask(folder,'localcheck'+str(a),prompt,view(frames,a-2,b+2,width=430),parse,True)
            record['fix']=fix
            if not fix:continue
            if not in_scope(reasons,fix):
                record['reject']='outside requested attribute'
                continue
            t=apply_patch(before,fix)
        except (ValueError,InspectionError) as err:
            e['audit_missing']=True
            record['reject']=str(err)
            continue
        e.update(text=t,correction='visual edit')
        record['after']=t
    save(folder/'decisions.json',log)
    return out

# Narrow edits to the attribute that triggered the check. Never accept a leg
# correction from a torso-only query, even when the response sounds confident.
AWAY=r'\b(?:back (?:is )?(?:faces|facing|turned|toward the viewer|to the viewer|visible)|turned.back|back.facing|back view|fac(?:e|ing) away|turn(?:ing)? (?:the |your )?back)\b'
def in_scope(reasons,fix):
    old=fix['old'].lower()
    checks={'is the torso':r'turned.back|back.facing|fac(?:e|ing) away|torso|turn|trunk|away',
            'verify start':r'profil|fac|turn|torso|trunk|extend.{0,25}leg.{0,20}behind',
            'count only':r'twice|repeated|clap|times',
            'check for an impossible':r'then|return|back up',
            'check for front':r'leg|foot|heel|knee|back',
            'ankles':r'step|foot|ankle|stance',
            'both wrists':r'hip|waist|face|above|head',
            'screen-':r'left|right|hand|arm|rais|lift|drop|fist|wrist|lower|chest|waist',
            'check changed':r'left|right'}
    return any(r.lower().startswith(prefix) and re.search(pattern,old)
               for r in reasons for prefix,pattern in checks.items())

def back_uncertain(t,xy,a,b):
    if re.search(r'(?:turn it|fingers|hand) so the back|hand.{0,30}its back fac',t,re.I):return False
    if not re.search(AWAY,t,re.I):return False
    # A single frame with reversed shoulder IDs is common under occlusion.
    # Require a consistent reversal of BOTH shoulder and hip tracks, or abstain.
    z=xy[max(0,a-1):min(81,b+2)]
    rev=(z[:,5,0]-z[:,2,0]<-22)&(z[:,11,0]-z[:,8,0]<-10)
    if re.search(r'turn|rotate|face away',t,re.I) and not re.search(r'from|return|until.*front',t,re.I):
        if (xy[b,5,0]-xy[b,2,0]>45 and xy[b,11,0]-xy[b,8,0]>28):
            return True
    return not bool(np.any(rev[:-1]&rev[1:]))

def normalise(t,r):
    # Restore omitted screen prefixes only when the specific limb is in review.
    def side(m):
        return 'screen-'+m[0] if 'screen-'+m[0].lower() in r.lower() else m[0]
    t=re.sub(r'(?<!screen-)\b(?:left|right) (?:hand|arm|wrist|foot|leg|knee|heel|toe|shoulder|hip|elbow|finger)s?\b',side,t)
    t=re.sub(r'\b(?:the )?camera\b','the viewer',t,flags=re.I)
    return t

def tasks_for(t,raw,r,xy,a,b):
    todo=[]
    if additions(raw,t) and additions(r,t):
        todo.append('Restore original hand location and relation from the reference. No new back placement or wrist crossing.')
    if back_uncertain(t,xy,a,b) or re.search(r'\bturn(?:ing)? (?:the torso |the trunk )?away\b',t,re.I) and not re.search(AWAY,t,re.I):
        todo.append('No reliable back view. Omit the unsupported back-facing claim and turn away. Do not assert a substitute facing. Keep other actions.')
    if b-a<6 and re.search(r'\b(twice|repeatedly|three times)\b',t,re.I):
        todo.append('Omit unsupported rapid repetition count and contact. Retain a visible gesture and simultaneous movements.')
    if flags(t) or re.search(r'\b(?:ground|floor|planted|toe tilt)\b',t,re.I) or (
            re.search(r'flat|balls? of',t,re.I) and re.search('foot|feet|heel',t,re.I)):

        todo.append('Remove physical inference, arm depth order, palm facing, foot contact and meta language only. Preserve motion.')
    return todo

SCRIBE="""Make only the indicated deletions or corrections to an English dance command.
Use natural specific imperative English. Preserve the other actions, directions, screen sides and
locations exactly. Reference is for resolving omitted side labels and hand position only.
For joined hands preserve the original location and describe hands close together. Do not add
any motion. Never infer new positions, gestures, finger shapes, pressure, contact, depth or weight.
Forbidden words: press, touch, clasp, grip, contact, weight, balance, support, floor, ground,
flat, planted, camera. Do not say which wrist or arm crosses in front. No palm facing.
Use screen-left or screen-right, never bare left or right for limbs. If the side cannot be
verified, omit the side only. Return {"lines":[[0,"..."]]} for supplied ids in order. """

def finish_checks(folder,events,raw,review,xy):
    from .editor import read_lines
    out=[e.copy()for e in events]
    jobs=[]
    for i,(e,s,r) in enumerate(zip(out,raw,review,strict=True)):
        t=normalise(e['text'],r['text'])
        if additions(s,t) and additions(r['text'],t):
            t=normalise(s,r['text'])
            e['correction']='restore source relation'
        t=local_wording(t)
        if 'ambiguous side' in flags(t) and not flags(r['text']):
            t=r['text']
        e['text']=t
        e['unresolved']=False
        todo=tasks_for(t,s,r['text'],xy,*e['f'])
        if todo:jobs.append([i,t,todo,r['text']])
    for i,src,rules,ref in jobs:
        e=out[i]
        def parse(x):
            t=read_lines(x,1)[0]
            errors=tasks_for(t,raw[i],ref,xy,*e['f'])
            if errors:raise ValueError('Remove: '+str(flags(t))+', '.join(errors))
            if any('back view' in rule for rule in rules) and re.search(
                    r'\b(?:away|back.facing|turned.back|back (?:faces|turned)|facing the back)\b',t,re.I):
                raise ValueError('Delete turn or facing entirely. Keep arm, leg and head motion.')
            if additions(src,t):raise ValueError('No new back or wrist crossing')
            if any(('screen-'+side) in t.lower() and ('screen-'+side) not in (src+' '+ref).lower()
                   for side in ('left','right')):raise ValueError('No new side')
            if not any('back view' in rule for rule in rules):
                for word in ('forward','pulse','profile','fingertips','overhead'):
                    if word in src.lower() and word not in t.lower():
                        raise ValueError('Preserve '+word)
            if len(t.split())>len(src.split())+7:raise ValueError('Minimal edits only')
            return t
        prompt=SCRIBE+encode(dict(id=0,command=src,required_edits=rules,
                    forbidden=flags(src),reference=ref if 'ambiguous side' in flags(src) else ''))
        try:
            t=ask(folder,'constrainF'+str(e['f'][0]),prompt,validate=parse)
            e.update(text=t,correction='attribute reduction')
        except ValueError:
            retry="""Simplify only the flagged phrase. Remove unsupported claims entirely,
including the associated verb if necessary. Preserve visible arm and leg paths and other
actions in the original order. Keep all screen sides. A lifted foot needs no mention of a
floor, a heel lift needs no mention of pressure, crossed arms need no front-to-back order.
When facing is unsupported, describe only other movements and omit the turn. No guesses.
Return {"lines":[[0,"English imperative"]]}."""+encode([src,rules,flags(src)])
            try:
                t=ask(folder,'omitF'+str(e['f'][0]),retry,validate=parse,think=True)
                e.update(text=t,correction='attribute reduction')
            except (ValueError,InspectionError):
                e['unresolved']=True
        except InspectionError:
            e['unresolved']=True
    return out

def motion_checks(folder,frames,xy,events):
    """Only recheck a disputed action. RGB still decides when tracks are unreliable."""
    log=[]
    out=[e.copy() for e in events]
    for e in out:
        a,b=e['f']
        src=e['text']
        checks=[]
        if re.search(r'\bclap\w*\b',src,re.I):
            checks.append('Describe hands approaching, held close or separating. No clap, contact or count. Specify their path.')
        overhead=re.search(r'in front of (?:the )?face',src,re.I) and all(
                xy[b,w,1]<xy[b,0,1]-65 for w in (4,7))
        if overhead:
            checks.append('Wrists above face. Check height and finger angle. Do not assign forearm depth order.')
        if re.search(r'\b(?:hold|keep)\b.{0,55}\b(?:foot|knee|leg)\b.{0,28}\b(?:lifted|raised|bent)\b',src,re.I):
            if any(xy[b,i,1]-xy[a,i,1]>55 and xy[a,i,1]<xy[a,23-i,1]-65 for i in (10,13)):
                checks.append('The elevated ankle descends. Distinguish holding from lowering the bent leg. Preserve arm motion.')
        if not checks:continue
        log.append(dict(f=e['f'],source=src,checks=checks))
        prompt="""Inspect these numbered consecutive frames. Use only the target interval. Rectify
the disputed detail in this English imperative instruction. Keep other actions and screen sides.
No claims about touch, floor, weight, contact, relative depth, support, clap or camera.
Return {"evidence":"start to end","text":"full corrected instruction"}. """+encode(
            dict(target=e['f'],source=src,checks=checks))
        def parse(x):
            t=sentence(x['text'])
            if flags(t) or additions(src,t) or re.search(r'\b(clap\w*|floor|ground|planted|camera)\b',t,re.I):
                raise ValueError('Only visible motion. Remove contact or depth.')
            if overhead and re.search('in front of (?:the )?face',t,re.I):
                raise ValueError('Both wrists project above face. Verify above head vs face. Keep diverging fingers if visible.')
            if any(side not in src.lower() for side in re.findall('screen-(?:right|left)',t.lower())):
                raise ValueError('Do not invent sides.')
            if len(t.split())>len(src.split())+14:raise ValueError('Avoid embellishment.')
            return t
        try:
            t=ask(folder,'motionF'+str(a),prompt,view(frames,a-2,b+2,width=407),parse,True)
            log[-1]['after']=t
            e.update(text=t,correction='motion check',unresolved=False)
        except (ValueError,InspectionError):
            e['audit_missing']=True
    for e in out:
        neutral=uncertain_profile(e['text'],xy,*e['f'])
        if neutral!=e['text']:
            log.append(dict(f=e['f'],source=e['text'],after=neutral,checks=['conflicting profile']))
            e.update(text=neutral,correction='profile conflict',audit_missing=True)
    save(folder/'motion_checks.json',log)
    return out

def local_wording(t):
    """Narrow substitutions with no new side or destination."""
    t=re.sub(r'\bRise (?=(?:both |the |your |that |one )*(?:screen-(?:left|right) )?(?:arm|hand|fist|elbow|foot|knee)s?\b)','Raise ',t)
    t=re.sub(r'\b([Rr]is(?:e|ing)) onto the ball of (the screen-(?:left|right)) foot',
             r'\1 on \2 forefoot',t)
    t=re.sub(r'\b([Rr]is(?:e|ing)) onto the balls of (?:both |your |the )?feet',
             r'\1 onto the toes',t)
    t=re.sub(r'\bon (?:the )?balls of (?:the )?feet\b','with heels lifted',t)
    t=re.sub(r'\btoe tilt (down|up)\b',r'toe angle \1',t)
    t=re.sub(r'\b(in projection )?without touching\b','',t)
    return re.sub(r' +([,.])',r'\1',t).strip()


def uncertain_profile(text,xy,a,b):
    """Withhold a disputed side. A nose position alone cannot prove trunk facing."""
    m=re.search(r'\b(?:face |facing |to |into )(?:a )?(screen-(right|left)(?: in)? profile)\b',text,re.I)
    if not m or a>=b:return text
    x=xy[max(a,b-2):b+1,:,0]
    offset=x[:,0]-(x[:,2]+x[:,5])/2
    sign=1 if m[2].lower()=='right' else -1
    if np.all(sign*offset < -14) and np.all(abs(x[:,2]-x[:,5])<70):
        prefix=text[:m.start(1)]
        replacement='profile' if prefix.endswith(('a ','to ','into ')) else 'sideways'
        return prefix+replacement+text[m.end(1):]
    return text
