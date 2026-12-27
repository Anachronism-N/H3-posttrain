"""Evidence collection, temporal reconstruction, and sentence-local post-editing."""
from pathlib import Path
import json
import numpy as np
from .model import ask,save,encode
from .execution import ordered, POLICY
from .vision import view,observed,interval,sentence
from .motion import analyze,english,region


def windows(hints):
    groups=[]
    for cue in sorted(hints,key=lambda e:(e['region'],e['f'])):
        a,b=cue['f']
        kind=cue['region']
        a=max(0,a-3)
        b=min(80,b+3)
        if groups and groups[-1][0]==kind and a<=groups[-1][2]+2 and b-groups[-1][1]<22:
            groups[-1][2]=max(b,groups[-1][2])
        else:
            groups.append([kind,a,b])
    # Hands are often absent from pose records. Check each interval independently.
    for a in range(0,81,18):
        b=min(a+17,80)
        if not any(k=='hands' and s<=a and t>=b for k,s,t in groups):
            groups.append(['hands',max(0,a-1),min(80,b+1)])
    return groups


LOCAL="""You see consecutive, consistently cropped frames at 16 fps. Read their printed numbers.
Record only visible evidence. Use viewer screen-left and screen-right. Do not use the dancer's
anatomical labels. A cropped-out joint is unknown. Record repeated actions separately with releases.
Do not guess contact, support, purpose or force. If ambiguous omit that attribute. No scenery.
Return {"events":[{"f":[start,end],"text":"Short concrete English observation."}]}.
All intervals inclusive within the displayed frames. Return an empty list if nothing can be verified.
"""
TASKS={
 'legs':"""Track each knee and foot. Check for short alternating bends and returns. Separate one
repeated knee bend from holding the knee bent, and lifting a knee from curling a heel backward.
For each bend specify its most flexed frame. Look for crossings and distinguish heel lifts from steps.""",
 'feet':"""Track both shoes. For each change distinguish toe tilting upward from heel lifting.
Name the side on screen, include the return. Avoid any conclusion about contact unless clear.""",
 'hands':"""Follow fingertips, open vs curled hands, wrist flexion, overlap and release, recognizable
gestures, which hand changes, and direction the fingers point at each distinct state. Give tight ranges
for any crossings. Separate visible palm surface from back of hand. Omit uncertain palm orientations.
Overlap in projection is not physical contact. If the crop shows no hands return an empty list.""",
 'body':"""Trace facing, head, torso, turning, hip and shoulder changes. Find exactly when front, profile
or back is visible. State the first frame of returning to face the viewer when clear."""}


def local(frames,folder,xy,hints):
    def inspect(item):
        k,a,b=item
        box=region(xy,a,b,k)
        w=min(460,round(620*(box[2]-box[0])/(box[3]-box[1])))
        images=view(frames,a,b,box,max(200,w))
        q=LOCAL+TASKS[k]+f' Range F{a} to F{b}.'
        data=ask(folder,f'crop-{k}-{a}-{b}',q,images,lambda x:observed(x,a,b))
        return [dict(e,region=k,box=box) for e in data]
    return [e for group in ordered(inspect, windows(hints)) for e in group]


def overlap(f,a,b):
    return f[1]>=a and f[0]<=b


def intersect(rows,a,b):
    return [r for r in rows if overlap(r['f'],a,b)]


def cues(ms,notes,details,hints,a,b):
    return dict(whole=intersect(notes,a,b),
            closeups=[[r['f'],r['region'],r['text']] for r in intersect(details,a,b)],
            possible_transitions=intersect(hints,a,b),
            pose=[[e['id'],e['f'],e['text'],bool(e['flags'])] for e in intersect(ms,a,b)])


SYNTH="""Act as a dance movement notator. Reconstruct the actual movement, checking consecutive
numbered frames at 16 fps against independent whole-body and cropped observations. MotionScript
pose has [id,interval,text,risk]. Its anatomical tracks can swap sides. Use it only as a reminder to
look, never as proof. Projected ankle height does not establish a jump or weight. A small hand gap
does not establish contact. Where notes conflict, trust clearly visible movement. Discard unverified
claims and keep the verifiable rest. No references to notes, coordinates, frames or cameras in prose.
Write precise English choreography in the imperative. Use only viewer screen-left and screen-right.
Track changes of direction and level, arm path and endpoint, legs, knee releases, steps, head, trunk,
turning, fingers, hand shape and wrist angle. Describe palm orientation ONLY if the palm surface is
plainly visible. Ignore facial expression, outfit and setting. For each change describe simultaneous
movements together. Separate repeats and returns into their own timed instructions. Use concise,
complete sentences with concrete subjects and familiar dance verbs. No summary or limit on actions.
Provide an ordered sequence of non-overlapping inclusive intervals covering the requested frames once,
even across holds. New action or reversal warrants a new interval. Do not subdivide a sustained movement
arbitrarily. Read the surrounding frames for continuity but do not describe them outside the window.
Return {"events":[{"f":[start,end],"text":"One or two short English instructions."}]}.
"""


def sequence(x,a,b):
    data=observed(x,a,b)
    pos=a
    for e in data:
        if e['f'][0]!=pos:
            raise ValueError(f'Cover {a}..{b} exactly once, without gaps or shared endpoints')
        pos=e['f'][1]+1
    if pos!=b+1:
        raise ValueError(f'Start at {a} and finish at {b}, including holds')
    return data


def draft(frames,folder,ms,notes,details,hints):
    def window(a):
        b=a+26
        data=cues(ms,notes,details,hints,a,b)
        q=SYNTH+f' Cover exactly F{a}..F{b}.\n'+encode(data)
        return ask(folder,'draft'+str(a),q,view(frames,a-2,b+2,width=352),lambda x:sequence(x,a,b),True)
    return [e for group in ordered(window, [0,27,54]) for e in group]


def generate(row,p,folder,frames,notes,phase):
    ms=english(row)
    hints,xy=analyze(p)
    save(folder/'ms.json',ms)
    save(folder/'hints.json',hints)
    details=local(frames,folder,xy,hints)
    save(folder/'detail.json',details)
    events=draft(frames,folder,ms,notes,details,hints)
    save(folder/'draft.json',events)
    if phase!='run':
        return finish(row,folder,frames,events,ms,notes,details,hints,xy,phase)


def blocks(rows,limit=16):
    group=[]
    for e in rows:
        if group and e['f'][1]-group[0]['f'][0]>=limit:
            yield group
            group=[]
        group.append(e)
    if group:
        yield group


AUDIT="""Review one English dance script against the actual consecutive RGB frames at 16 fps.
This is an editing task. Keep correct fine detail and the main dancer only. You may correct boundaries,
split events at a change or return, and add a simultaneous action missing from the draft. Keep useful
holds, wrist motion, hand shape, torso, head, turns, feet and steps. Do not compress the routine.
First track both feet, including any toe tilts or consecutive knee pulses and their releases.
Then trace each arm through any turn. Distinguish a hand staying at waist height from rising.
Compare first and last positions to avoid inventing movement. Check each disputed attribute directly.
The local notes are independent suggestions, not facts. Do not copy an unsure guess. In particular:
- Two fingers or wrists overlapping on screen does not mean they physically touch. Use approach,
  align, overlap, cross, separate. Do not infer pressure, balance, support, contact, weight or forces.
- Do not infer palm facing from finger direction. Omit facing if surfaces are ambiguous. Do not
  guess which wrist is in front. Keep observable fingertip directions and finger shape.
- An occluded leg can move without its anatomical side being known. Use 'one leg' if unsure.
- Use screen-left and screen-right only. No anatomical labels. Keep side naming consistent through a
  crossing, then re-establish visible locations. Do not describe the camera, video, clothing or setting.
Give natural specific English instructions in the imperative, no IDs or numbers in prose. Each
interval is inclusive. Exactly partition the target period, no gaps or overlaps. Extra frames are
context only. A repeated motion needs a new event after its release. Preserve every clear repeat.
Return {"events":[{"f":[first,last],"text":"Precise instruction."}],"changes":["brief reasons"]}.
"""


def review(frames,folder,events,details,hints):
    def inspect(group):
        a,b=group[0]['f'][0],group[-1]['f'][1]
        local=[[e['f'],e['region'],e['text']]for e in intersect(details,a,b)]
        q=AUDIT+f'\nTarget F{a}..F{b}. '+encode(dict(draft=group,local=local))
        return ask(folder,'review'+str(a),q,view(frames,a-2,b+2,width=407),lambda x:sequence(x,a,b),True)
    return [e for group in ordered(inspect, blocks(events)) for e in group]


def finish(row,folder,frames,events,ms,notes,details,hints,xy,phase):
    result=review(frames,folder,events,details,hints)
    save(folder/'review.json',result)
    if phase!='audit':
        return release(row,folder,frames,result,ms,notes,details,hints,xy,phase)


def release(row,folder,frames,result,ms,notes,details,hints,xy,phase):
    from .probes import probe,stills,reobserve
    from .editor import polish,translate,overlaps,flags,proofread,patch
    from .model import NAME
    focus=probe(frames,folder,xy,hints)
    save(folder/'focus.json',focus)
    evidence=phase in ('check34','translate34')
    guarded=evidence or phase in ('check32','translate32')
    micro=stills(frames,folder,xy,hints,guarded=True) if guarded else stills(frames,folder,xy,hints)
    save(folder/'stills.json',micro)
    focus+=micro
    clean=polish(folder,result,focus,hints)
    save(folder/'polished.json',clean)
    if guarded:
        from .detail_guard import language,restrict_flow
        suggestions=language(folder,clean)
        clean=[dict(f=e['f'],text=restrict_flow(e['text'],t))
               for e,t in zip(clean,suggestions,strict=True)]
    else:
        clean=proofread(folder,clean,micro)
    save(folder/'flow.json',clean)
    clean=patch(folder,clean,result,micro)
    save(folder/'repaired.json',clean)
    clean=reobserve(frames,folder,xy,hints,clean,micro)
    from .limits import limit,last_pass,foot_review_flags
    save(folder/'prelimit.json',clean)
    from .fidelity import prepare,verify,finish_checks,motion_checks
    raw=json.loads((folder/'english.json').read_text())
    pre=[e.copy() for e in clean]
    clean=last_pass(folder,limit(folder,[e.copy()for e in clean],xy),xy)
    clean=prepare(folder,clean,raw,result,pre)
    save(folder/'base.json',clean)
    clean=verify(folder,frames,xy,clean,result)
    clean=finish_checks(folder,clean,raw,result,xy)
    clean=motion_checks(folder,frames,xy,clean)
    from .grounding import check
    clean=check(folder,frames,xy,clean,result,raw)
    if guarded:
        from .safe_edit import check as phase_check
        clean,log=phase_check(clean,xy,result,raw,json.loads((folder/'polished.json').read_text()),
                              json.loads((folder/'flow.json').read_text()),micro)
        save(folder/'phases.json',log)
    if evidence:
        from . import evidence_guard
        save(folder/'proposal32.json',clean)
        clean=evidence_guard.check(folder,frames,clean,xy,result,raw,prune=POLICY.get().prune)
    save(folder/'limited.json',clean)
    if phase in ('translate','translate32','translate34'):
        save(folder/'zh.json',translate(folder,clean))
    for e in clean:
        e['flags']=flags(e["text"])+foot_review_flags(e,notes)
        e['flags'].extend(e.get('evidence_review',[]))
        if e.get('needs_review'):e['flags'].append('grounding review')
        if e.get('audit_missing'):e['flags'].append('visual correction unverified')
        if e.get('unresolved'):e['flags'].append('manual review')
        for field,items in [('motion',ms),('blind',notes),('crops',details),('checks',focus)]:
            e[field]=[r.get('id',i) for i,r in enumerate(items) if overlaps(e,r)]
        if any(focus[i]['fact']=='unavailable' for i in e['checks']):
            e['flags'].append('optional check unavailable')
    return dict(id=row['id'],split=row['split'],fps=16,model=NAME,video_sha256=row['video_sha256'],
                pose_sha256=row['pose_sha256'],caption=' '.join(e['text'] for e in clean if e.get('include_in_caption',True)),events=clean,
                **({'pe':'3.4'} if evidence else {}))
