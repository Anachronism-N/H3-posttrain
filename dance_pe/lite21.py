"""PE-Lite 2.1. Constrained counterproposals followed by a separate RGB A/B test."""
import hashlib
import re
from . import editor, lite2, model, pipeline, vision
from .execution import ordered
from .model import encode, save

VIEW = """You see consecutive numbered original frames at 16 fps. F indices are absolute and inclusive. Follow only the main moving dancer, never a spectator or a reflection. State screen-left and screen-right exactly as seen by the viewer (L and R printed at the edges), never mirror. A screen-left arm starts at the screen-left shoulder even when the hand crosses the midline. Travel direction and endpoint are separate. Read each frame at its actual time. Judge a one-frame event by that instant, with nearby frames for motion.
"""
CHECK = """Audit English choreography against RGB. In each interval find concrete visual mistakes, not style differences. Do not trust repeated claims. Check these tests separately.
* For each held object or contact, trace each visible hand to its endpoint. Is the object actually moving with the hand? Overlap is not contact. For a claimed crossing, track both wrists on successive frames: do they actually exchange order or overlap with forearms forming an X, or are both moving together? A hand passing the chest is not necessarily a crossed pair. Check every repetition. Preserve true crossings.
* A face hidden by a prop does not imply turning the body. Check the chest, head and shoulders separately. Distinguish a transition edit from continuous motion.
* Verify screen identity at the proximal joint, then direction and endpoint, separately for both arms and legs. Is one limb moving while the other holds? Check the peak and release of each change. Preserve correct hand shapes, knee lifts, extensions, bends and concurrent details. Distinguish the foot that moves from one already planted. Never infer an extra step, toe contact or support from occlusion.
* If a fine attribute cannot be seen (finger sign, contact, object grasp, depth, repetition), replace only that unsupported predicate by the closest directly visible motion at the same time. Preserve all other details. Never invent a new action to fill a gap.
Return JSON {"edits":[{"first":integer,"kind":"contact|cross|object|turn|side|path|pose|repeat|occlusion","old":"EXACT contiguous substring","new":"short visible correction","why":"brief concrete visual evidence with frame number"}]}. Empty edits if nothing to correct. first is the start frame of the given cue. Fix ALL occurrences of a false repeated claim. Each patch must be minimal, disjoint, in grammatical English when substituted and leave other clauses untouched. No full cue rewrites, cosmetic edits, numerical frame tags, explanations or uncertainty in replacement text. No generic shortening. Quote old exactly including capitalization. Do not change timestamps.
"""
JUDGE = """You are an independent dance annotator. Look at the video before judging each local difference. A and B are candidates in random order. No preference for long or short. Judge ONLY the words in double brackets in that time interval; context outside brackets may itself be inaccurate. Do not vote on text outside the brackets. Which alternative is directly supported by the frames? State concrete evidence with the frame number. Keep visible finer details over an equally true generic version. For an obscured or contradicted specific claim, prefer a visibly accurate weaker description. If neither, or the distinction is ambiguous, answer ?. Do not add any prose outside JSON.
Inspect both wrists independently before deciding crossing, contact, gripping or clapping. Crossing the body is not the same as crossing each other. Check depth and props by following what actually moves. Verify a turn by the torso, not the face alone. For side changes follow the limb from its starting shoulder or hip. Check moving vs stationary foot. Choose a side only if positively visible.
Output {"votes":[{"id":integer,"pick":"A" or "B" or "?","why":"concise frame-specific observation"}]}.
"""
KINDS = {'contact','cross','object','turn','side','path','pose','repeat','occlusion'}
DANGER = re.compile(r"\b(cross|uncross|clasp|join|grip|grasp|catch|clap|touch|interlock|grab|embrace|kick|spin|jump|hop|leap|twirl|release|again|twice|repeat|additional|together|another|support|weight|heart|punch|tap|hook|toy|prop|fist|land|back[- ]facing)\w*\b",re.I)
def labels(t):
    return {m.group(1).lower() for m in DANGER.finditer(t)}


def validate_edits(x):
    if not isinstance(x['edits'],list):
        raise ValueError('edits must be an array')
    return x['edits']


def validate_votes(x):
    if not isinstance(x['votes'],list):
        raise ValueError('votes must be an array')
    return x['votes']


def reject(t,old,new,short_ok=False):
    if not old or t.count(old)!=1:
        return 'Missing or ambiguous source span'
    pos=t.index(old)
    if (pos and t[pos-1]=='-') or t[pos+len(old):].startswith('-'):
        return 'Split hyphenated word'
    if (pos and t[pos-1].isalnum() and old[0].isalnum()) or (pos+len(old)<len(t) and t[pos+len(old)].isalnum() and old[-1].isalnum()):
        return 'Partial word'
    if not new or new==old or len(old.split())>28 or len(new.split())>len(old.split())+8:
        return 'Unbounded edit'
    if not short_ok and (len(new.split()) < .48*len(old.split()) or len(t.split())>=14 and len(old.split())>.83*len(t.split())):
        return 'Excessive loss of context'
    if re.search(r'[\[\]{}\n\d\u4e00-\u9fff]|\b(?:image|video|uncertain|apparently|possibly|maybe|unclear|appears|anatomical|camera view|obscured|cannot|frame|visible|seems)\b',new,re.I):
        return 'Non-choreography text'
    if re.search(r'(?<!screen-)\b(?:left|right)\b',new,re.I):
        return 'Unqualified side'
    if labels(new)-labels(old):
        return 'New risky assertion'
    return ''


def proposals(rows,raw):
    candidates=[]
    for r in raw:
        if not isinstance(r,dict) or type(r.get('first'))!=int or r['first'] not in rows:
            continue
        a=r['first']
        b,t=rows[a]
        if not all(isinstance(r.get(k),str) for k in ('kind','old','new','why')):
            continue
        old,new=r['old'].strip(),r['new'].strip()
        reason=reject(t,old,new)
        if r['kind'] not in KINDS or not r['why'].strip():
            reason='Missing category or evidence'
        candidates.append(dict(first=a,last=b,kind=r['kind'],old=old,new=new,why=r['why'],
                               accepted=False,decision=reason))
    return candidates


def ballots(rows,candidates):
    items=[]
    for i,p in enumerate(candidates):
        if p['decision']:
            continue
        orig=rows[p['first']][1]
        before,after=orig.split(p['old'])
        # Deterministic, independent ordering, no draft or justification shown.
        bit=hashlib.sha256(encode([p['first'],orig,p['new']]).encode()).digest()[0]%2
        p['target']='AB'[bit]
        items.append(dict(id=i,f=[p['first'],p['last']],**{
            k:before+'[['+(p['new'] if k==p['target'] else p['old'])+']]'+after for k in 'AB'}))
    return items


def resolve(rows,edits,votes):
    choices={}
    for v in votes:
        if isinstance(v,dict) and type(v.get('id'))==int:
            i=v['id']
            choices[i]=v if i not in choices else {}
    results={}
    for a,(b,t) in rows.items():
        changes=[]
        for i,p in enumerate(edits):
            if p['first']!=a or p['decision']:
                continue
            v=choices.get(i,{})
            p['pick']=v.get('pick','?')
            p['decision']=str(v.get('why') or 'No unique supporting vote')
            if p['pick']!=p.get('target') or not isinstance(v.get('why'),str) or not v['why'].strip():
                continue
            start=t.index(p['old'])
            end=start+len(p['old'])
            if any(l<end and r>start for l,r,_ in changes):
                p['decision']='Overlapping change'
                continue
            changes.append((start,end,p))
        text=t
        for l,r,p in sorted(changes,reverse=True):
            text=text[:l]+p['new']+text[r:]
            p['accepted']=True
        if len(text.split())<.70*len(t.split()) or re.search(r'\b(screen-left|screen-right)\s+\1\b',text):
            for _,_,p in changes:
                p.update(accepted=False,decision='Combined changes failed cue check')
            text=t
        results[a]=text
    return results


def refine(base,frames,folder,translate=False,xy=None):
    from . import contact21,evidence21
    save(folder/'base21.json',base)
    if any(not any(a<=e['f'][0]<=e['f'][1]<=b for a,b in lite2.BANDS) for e in base['events']):
        raise ValueError('Expected v2 captions contained within each fusion window')
    def window(ab):
        a,b=ab
        cues=[[e['f'],e['text']] for e in base['events'] if a<=e['f'][0]<=b and e['include_in_caption']]
        rows={f[0]:(f[1],t) for f,t in cues}
        if not rows:
            return {},[]
        raw=model.ask(folder,'v21check'+str(a),VIEW+CHECK+encode(cues),
                      vision.view(frames,a-1,b+1,width=466),validate_edits,True)
        edits=proposals(rows,raw)
        items=ballots(rows,edits)
        votes=[]
        if items:
            votes=model.ask(folder,'v21vote'+str(a),VIEW+JUDGE+encode(items),
                            vision.view(frames,a-1,b+1,width=512),validate_votes,True)
        return resolve(rows,edits,votes),edits
    parts=ordered(window,lite2.BANDS)
    paired=[dict(p,source='paired') for _,patches in parts for p in patches]
    rows={e['f'][0]:(e['f'][1],e['text']) for e in base['events'] if e['include_in_caption']}
    evidence=contact21.observe(frames,folder,base['events'])
    raw=contact21.propose(folder,base['events'],evidence)
    focus=evidence21.focused(rows,evidence,proposals(rows,raw),reject,labels)
    for edit in focus+paired:
        veto=evidence21.isolate_attributes(edit,rows[edit['first']][1],evidence)
        if veto:
            edit.update(accepted=False,prior_decision=edit['decision'],decision=veto,scope_veto=True)
            continue
        veto=evidence21.check_step_side(edit,xy)
        if veto:
            edit.update(accepted=False,prior_decision=edit['decision'],decision=veto,pose_veto=True)
    texts,edits=evidence21.combine(rows,focus,paired)
    save(folder/'edits21.json',edits)
    events=[]
    for e in base['events']:
        a=e['f'][0]
        t=texts.get(a,e['text'])
        event=dict(e,text=t,correction=t!=e['text'],patches=[j for j,p in enumerate(edits) if p['first']==a and p['accepted']])
        if event['correction']:
            event['flags']=editor.flags(t)
        events.append(event)
    pipeline.sequence(dict(events=events),0,80)
    save(folder/'limited.json',events)
    if translate:
        save(folder/'zh.json',editor.translate(folder,events))
    return dict(base,pe='lite-2.1',events=events,
                caption=' '.join(e['text'] for e in events if e['include_in_caption']))
