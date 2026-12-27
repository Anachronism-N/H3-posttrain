"""PE-Lite: 3 independent RGB windows, 3 evidence fusions, bounded visual checks, 1 text edit."""
import re
import numpy as np
from . import model, vision, motion, editor, phases, pipeline, detail_guard
from .execution import ordered
from .model import encode, save

BANDS = [(0,26),(27,53),(54,80)]
SEE = """You are a dance movement observer. Study consecutive numbered 16 fps RGB frames.
Observe the principal dancer only. Each frame label L and R means image left and right as seen by the viewer. Never assume anatomical sides.
First follow the feet, knee flexion and releases, hips, travel and turns. Then follow the elbows, wrists, shoulders, arms, head and torso, and clearly visible finger or hand shapes. Track a limb from its shoulder or hip at onset through crossings. Use neutral names when hidden. Record small changes, repeated motions and their returns separately, including simultaneous motion. Distinguish raising the elbow from raising the hand, holding from moving, and a partly completed gesture from reaching the endpoint. Describe the direction, start and end relative to the body. Look for short intermediate changes, not just the endpoints of the window.
Do not infer foot contact, weight transfer, grip, depth order between crossing limbs or palm orientation. Never bridge across a shot transition. Ignore clothes, scenery and people in the background.
Return JSON {"events":[{"f":[first,last],"text":"Specific short English observation."}]} in temporal order, with absolute inclusive integer frame ranges within the requested band. The additional frames are context only. No frame numbers in text. Ranges can overlap. Use screen-left and screen-right for image sides.
"""

def observe(frames,folder):
    def one(ab):
        a,b=ab
        return model.ask(folder,'liteWatch'+str(a),SEE+f'Report F{a} through F{b}.',
                         vision.view(frames,a-2,b+2,width=330),lambda z:vision.observed(z,a,b))
    return [e for sub in ordered(one,BANDS) for e in sub]

MERGE = """Write actual dance choreography from consecutive 16 fps RGB frames of the main dancer. Reconstruct the movements directly. Then reconcile the independent observations, possible changes, and projected pose cues with the images. Remember to check movements missing from ALL notes. Notes and inferred tracks can be wrong, especially in profile, reflections, crowds, occlusion or a shot change. Ignore an incorrect note. Never follow background people. A final extra close-up, if indicated, is the same instant as its numbered full frame, NOT an additional movement.
Use viewer screen-left/screen-right only, relative to the image edges. Fix arm identity by the shoulder where it starts, not the wrist location at the end. A track name in the pose cues is an estimated anatomical label, NOT the side on screen. Use 'one arm', 'the bent arm', 'the other foot' if identity is uncertain. Never infer a turn from the head alone. Follow the chest/shoulders. Describe the wrist relative to the dancer, separating a lifted elbow from a raised hand. Separate holding a position from moving into it. Do not complete a move past the end of the target.
Capture the complete sequence. Describe changes of level and direction, wrist flexion, hand path relative to landmarks, clearly readable finger shape/direction, knee pulses and straightening, foot reach, returns, changes of facing, torso, hips and head. Preserve each distinct brief phase, release, reversal, pause and repeat. Combine simultaneous movements of different body parts in the same interval. Never invent depth ordering of crossed limbs, contact, balance, weight, force, palm orientation, hidden footwork or a step from blur. Do not name clothes, scenery, camera, frames, drafts or coordinates in the text. Use clear natural English imperatives.
Partition the entire requested range ONCE into successive inclusive integer frame intervals without gaps or overlaps. Use tight action boundaries. Do not force a new action from a hold. Separate a clear shot transition as its own interval with text "Scene transition." Otherwise give one or two concrete instructions per interval. Return JSON {"events":[{"f":[start,end],"text":"..."}]}. Context frames are outside the requested bounds.
"""

CHECK = """Audit specific English dance cues using the consecutive 16 fps frames of the main dancer. A cue is a hypothesis. Compare the first and last frame of EACH listed interval and track the intermediate path. Stop at the given endpoint. Use image screen-left and screen-right. Track an arm by its starting shoulder, not the hand's x position. Ignore background people. Distinguish raising an elbow from raising a wrist, holding from arriving, partial from complete rotation, approach from crossing. Omit uncertain palm direction, contact, weight or depth order. Do not fill invisible detail.
Return JSON {"checks":[{"id":0,"decision":"keep","old":"","new":"","evidence":"Short visual fact."}]} for the exact ids in order. Decision must be keep, fix, unclear, or transition. For fix replace one UNIQUE EXACT quote from this cue using old and new. Keep unrelated actions, detail and ordering intact. Never rewrite for style, never add new movements or guess an anatomical side. For a clear shot cut or dissolve covering the whole cue use transition. Use unclear if undecidable. Never describe the background. Context only outside the quoted intervals.
"""

EDIT = """Polish the ordered English dance directions for grammar, capitalization, punctuation and articles only. Keep ALL other words in order. No interpretive edits. No merging, splitting or changing sides. Return exactly one line per id, in order, as JSON {"lines":[[0,"..."]]}. Keep imperatives and every simultaneous action.
"""

def closeup(xy,hints,a,b):
    # One repeat image at most, keeping the whole request within 32 images.
    pool=[]
    for h in hints:
        if h['region'] not in ('hands','legs','feet'):
            continue
        u,v=h['f']
        if v<a or b<u:continue
        instant=h.get('peak')
        t=min(b,max(a,instant if instant is not None else (u+v)//2))
        k=h['region']
        box=motion.region(xy,t,t,k)
        w,hgt=box[2]-box[0],box[3]-box[1]
        if 95<=w<=660 and 95<=hgt<=800 and hgt<=2.8*w:
            pool.append((int(k!='hands'),w*hgt,t,k,box))
    if pool:
        _,_,t,k,box=min(pool)
        return dict(frame=t,region=k,box=box)


def fuse(frames,folder,notes,ms,xy,hints):
    def one(ab):
        a,b=ab
        data=pipeline.cues(ms,notes,[],hints,a,b)
        frames_in=vision.view(frames,a-2,b+2,width=352)
        extra=closeup(xy,hints,a,b)
        if extra:
            f=extra['frame']
            frames_in+=vision.view(frames,f,f,extra['box'],width=350)
            data['last_image_repeats_frame']=f
        prompt=MERGE+f' Cover F{a} through F{b} exactly. '+encode(data)
        events=model.ask(folder,'liteFuse'+str(a),prompt,frames_in,
                         lambda z:pipeline.sequence(z,a,b),True)
        return events,extra
    groups=ordered(one,BANDS)
    return [e for group,_ in groups for e in group],[extra for _,extra in groups if extra]


def risks(e,xy):
    s=e['text']
    a,b=e['f']
    info=phases.evidence(xy,e['f'])
    marks=editor.flags(s)+phases.candidates(e,s,s,info)
    if re.search(r'\b(?:cross\w*|overlap\w*|meet\w*|join\w*|interlac\w*|together|touch\w*)\b',s,re.I):
        marks.append('overlap or endpoint')
    if re.search(r'\b(?:turn\w*|rotat\w*|pivot\w*|spins?|facing|profile|transition|backward|behind)\b',s,re.I):
        marks.append('facing or depth')
    if re.search(r'\b(?:fingers?|thumbs?|fists?|palm\w*|index|pinky|clenched|grip)\b',s,re.I):
        marks.append('hand detail')
    if b-a<=2 and re.search(r'\b(?:then|return|again|twice|both|before)\b',s,re.I):
        marks.append('short sequence')
    if re.search(r'\b(?:feet|foot|legs?|toe\w*|heels?|knees?|steps?|kick\w*)\b',s,re.I):
        if not np.isfinite(xy[a:b+1,[10,13]]).all():
            marks.append('ankle visibility')
        else:
            from .evidence_guard import releasing_knees
            if re.search(r'\b(?:bend|deepen|squat|sink|dip|flex)\w*\b',s,re.I) and releasing_knees(xy[a:b+1]):
                marks.append('knee direction')
    if 'screen-' in s and info.get('shoulder_order_stable') is False:
        marks.append('side through turn')
    return list(dict.fromkeys(marks))


def apply(cue,ans):
    """Preserve existing evidence outside one bounded edit."""
    t=cue['text']
    if ans['decision']!='fix':
        return t
    old,new=ans.get('old'),ans.get('new')
    if not isinstance(old,str) or not isinstance(new,str) or not old.strip() or t.count(old)!=1:
        return t
    candidate=t.replace(old,new,1).strip()
    candidate=re.sub(r'\s+([.,])',r'\1',candidate)
    if (len(candidate.split())<max(2,len(t.split())*.58) or len(candidate.split())>len(t.split())+5
        or len(old.split())>max(9,len(t.split())*.72)
        or re.search(r'\b(?:frame\w*|camera|looks|perhaps|seems|clothing|instead|uncertain|obscured|visible|unknown|unclear|scene|video|occluded|evidence|dancer)\b|\bF\d+',new,re.I)
        or editor.flags(candidate) or detail_guard.adds_detail(candidate,t)
        or re.search(r'^[\s,.]|[.,]{2}',candidate)):
        return t
    try:return vision.sentence(candidate)
    except ValueError:return t


def audit(frames,folder,events,xy):
    tagged=[dict(id=i,f=e['f'],text=e['text'],risks=risks(e,xy)) for i,e in enumerate(events)]
    def one(ab):
        rows=[e for e in tagged if ab[0]<=e['f'][0]<=ab[1] and e['risks']]
        if not rows:return []
        ids=[r['id'] for r in rows]
        def parse(x):
            results=x['checks']
            if [y['id'] for y in results]!=ids:raise ValueError('Required ids '+str(ids))
            if any(y['decision'] not in ('keep','fix','unclear','transition') or
                   not isinstance(y.get('evidence'),str) for y in results):
                raise ValueError('Need decision and evidence per id')
            return results
        a,b=rows[0]['f'][0],rows[-1]['f'][1]
        try:
            return model.ask(folder,'liteCheck'+str(ab[0]),CHECK+encode(rows),
                             vision.view(frames,a-1,b+1,width=400),parse)
        except (ValueError,model.InspectionError):
            return [dict(id=i,decision='unclear',evidence='check unavailable') for i in ids]
    answers={q['id']:q for group in ordered(one,BANDS) for q in group}
    checked=[]
    for r in tagged:
        q=answers.get(r['id'])
        original=r['text']
        t=apply(r,q) if q else original
        flags=editor.flags(t)
        if q and q['decision']=='unclear':flags.append('visual uncertainty')
        if q and q['decision']=='fix' and t==original:flags.append('unapplied visual edit')
        special=original.strip('. ').lower()=='scene transition'
        if special or q and q['decision']=='transition':flags.append('scene transition')
        if not special and q and q['decision']=='transition':flags.append('transition disputed')
        r.update(answer=q,accepted=t!=original,checked=t)
        checked.append(dict(f=r['f'],text=t,flags=flags,include_in_caption=not special,
                            risks=r['risks'],correction=t!=original))
    save(folder/'lite_audit.json',tagged)
    return checked


def generate(row,p,folder,frames,notes,translate=False):
    ms=motion.english(row)
    hints,xy=motion.analyze(p)
    save(folder/'ms.json',ms)
    save(folder/'hints.json',hints)
    draft,extras=fuse(frames,folder,notes,ms,xy,hints)
    pipeline.sequence(dict(events=draft),0,80)
    save(folder/'draft.json',draft)
    save(folder/'crops.json',extras)
    checked=audit(frames,folder,draft,xy)
    save(folder/'review.json',checked)
    rows=[[i,e['text']] for i,e in enumerate(checked)]
    proposed=model.ask(folder,'liteEdit',EDIT+encode(rows),validate=lambda x:editor.read_lines(x,len(rows)))
    save(folder/'english.json',proposed)
    final=[]
    for e,t in zip(checked,proposed,strict=True):
        a,b=e['f']
        chosen=detail_guard.restrict_flow(e['text'],t)
        final.append(dict(e,text=chosen,
                 motion=[s['id'] for s in pipeline.intersect(ms,a,b)],
                 blind=[i for i,n in enumerate(notes) if pipeline.overlap(n['f'],a,b)],
                 crops=[i for i,c in enumerate(extras) if a<=c['frame']<=b],
                 checks=[len(final)] if e['risks'] else []))
    save(folder/'limited.json',final)
    if translate:save(folder/'zh.json',editor.translate(folder,final))
    return dict(id=row['id'],split=row['split'],fps=16,model=model.NAME,pe='lite-1',
                video_sha256=row['video_sha256'],pose_sha256=row['pose_sha256'],
                caption=' '.join(e['text'] for e in final if e['include_in_caption']),events=final)
