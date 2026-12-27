"""Constrained English PE. Timing, raw observations and review flags are immutable sidecars."""
import re
from .model import ask,encode,save
from .vision import sentence


def overlaps(e,q):
    return e['f'][0]<=q['f'][1] and q['f'][0]<=e['f'][1]


def guard(t):
    if re.search(r'\b(touch(?:es|ed|ing)?|contact|weight|balance[sd]?|supporting|press(?:es|ed|ing)?|grip(?:s|ping)?|grasp(?:s|ing)?|clasp(?:ed|s|ing)?|interlock(?:ed|s|ing)?)\b',t,re.I):
        return 'physical inference'
    if re.search(r'(?<!screen-)\b(left|right) (?:foot|heel|toe|leg|knee|ankle|hand|finger|wrist|elbow|arm|shoulder|hip)s?\b',t,re.I):
        return 'ambiguous side'
    if re.search(r'\b(frame\s*\d+|F\d+|camera|screen screen|appears? to|seems?|possibly|not visible|occluded|in projection|draft|image|viewer.s perspective)\b',t,re.I):
        return 'meta language'
    if re.search(r'\b(?:forearm|wrist|arm)s? (?:passing |crossing |positioned )?(?:in front of|over|behind) (?:the )?(?:other|screen-)',t,re.I):
        return 'depth order'
    if re.search(r'\b(?:palms? (?:are |both )?(?:fac\w+|turn\w*|up\w*|down\w*|inward\w*|outward\w*|forward\w*|backward\w*|toward\w*)|(?:up|down|forward|outward|inward)[- ]facing palms?)\b',t,re.I):
        return 'palm direction'
    if re.search(r'\b(?:arm|forearm|wrist|hand) in front[., ]|\b(?:resting|laid) (?:over|on) the (?:other|screen-)',t,re.I):
        return 'depth order'
    if re.search(r'\b(?:fingertips?|index fingers?) (?:meet|join|connect)|\bhold the screen-(left|right) leg with',t,re.I):
        return 'unsupported contact or ambiguous phrasing'
    return None


RULES="""You are the English post-editor for detailed dance choreography. The ordered timed draft
is your source. Retain every verified action, including simultaneous lower-body and upper-body
movement, every distinct repetition, return and pause. Maintain all intervals and line order.
Do not invent additional moves. Improve naturalness by removing redundancy, using specific active
imperatives, preserving motion paths, and making each pronoun's antecedent clear. Use familiar English.
Use 'screen-left' and 'screen-right' consistently for positions as seen. Never infer anatomical side.
Through crossings or turns, use 'one arm', 'the bent arm' or 'the raised hand' if side is unclear.
Keep fingertip direction and visible hand shapes but omit palm orientation and depth ordering between
crossing arms. Do not infer weight transfer, contact, pressure, support, which hand is in front,
or purpose. Fingers can approach, overlap, separate or form a shape. No physical touch or clasp claims.
Use 'open hands' rather than vague 'open palms'. Avoid references to the observer, video or occlusion.
If one detail is unsupported remove just that detail. Never replace an action by a generic dance summary.
A second list contains independent close-up checks at the indicated times. Use them only for the
specific attribute checked, ignoring unsupported embellishments, contact claims and wrong pronouns.
If there are multiple verified knee bends with releases, make each distinct. Keep each toe tilt.
When correcting a hand location during a turn, distinguish a lifted elbow from a raised hand.
The final still evidence is the most precise source for static position inside the frame.
Integrate any fingertip convergence vs divergence at each wrist crossing in the correct interval;
use the actual fingertip direction. Do not invent a contact. Where the wrist is below a lifted elbow
during a turn, keep the hand near its observed level. Visible side labels may swap during a turn:
omit the hidden hand if not observed. For legs hidden by a long garment omit uncertain side.
Do not interpret a heel raise as a toe tilt. Write lean, natural English. Avoid starting every
sentence with Hold or Keep. Retain a leg position once until it changes, not in every line.
For each id return one precise short English instruction. No pressure, clasping, palm facing, depth
order, weight or touching. Do not say 'in front' for crossed wrists. Do not say 'hold the leg with'.
Do not include timing, numerals, ids, labels or notes in prose.
Return a JSON object {"lines":[[0,"..."],[1,"..."]]} with every id exactly once.
"""


def read_lines(x,n):
    out=x['lines']
    if len(out)!=n or [r[0] for r in out]!=list(range(n)):
        raise ValueError(f'Need {n} lines, sequential ids from 0 to {n-1}')
    return [sentence(r[1]) for r in out]


def polish(folder,events,focus,hints):
    rows=[[i,r['f'],r['text']] for i,r in enumerate(events)]
    evidence=[]
    for q in focus:
        if q['fact'].lower() in ('unclear','unavailable'):continue
        measures=[h for h in hints if h['region']==q['region'] and q['f']==h['f']]
        # Only strengthen a short-cycle cue when an independent localized view supports it.
        if any('knee angle' in h['signal'] for h in measures) and not re.search('bend|flex|bent',q['fact'],re.I):
            continue
        evidence.append([q['f'],q['region'],q['fact']])
    prompt=RULES+encode(dict(draft=rows,closeups=evidence))
    lines=ask(folder,'english',prompt,validate=lambda r:read_lines(r,len(events)))
    save(folder/'english.json',lines)
    for j in range(3):
        issues=[i for i,t in enumerate(lines) if guard(t)]
        if not issues:break
        data=[[k,lines[i],guard(lines[i])] for k,i in enumerate(issues)]
        q="""Rewrite each flagged phrase in the given instruction. Remove the flagged inference and retain every other action.
FORBIDDEN words: clasp, clasped, press, pressing, touch, touching, contact, grip, weight, interlock,
supporting, balance, resting over. Do not assign depth order. Use 'cross the wrists' without saying
which is in front. Describe fingers drawing close or overlapping rather than touching or meeting.
Use 'bring both hands behind the back' instead of claiming a clasp. Keep the hand shape.
Use only screen-left or screen-right for limb side. Omit palm facing, physical contact, weight,
pressure and depth ordering between limbs. Retain shape, directions of fingers, position, separation,
wrist crosses, overlapping fingertips, foot tilts and knee bends. Use active imperatives in English.
No explanations. Return {"lines":[[0,"..."]]} with sequential IDs. """+encode(data)
        fix=ask(folder,'clean'+str(j),q,validate=lambda r:read_lines(r,len(issues)))
        for i,t in zip(issues,fix):lines[i]=t
    return [dict(f=r['f'],text=t) for r,t in zip(events,lines)]


class TranslationAlignmentError(Exception):
    """Split an invalid multi-line translation without retranslating the whole clip."""


def translate(folder,events,stage="zh"):
    data=[[i,e['text']] for i,e in enumerate(events)]
    def check(x):
        rows=x['lines']
        try:
            if [e[0] for e in rows]!=list(range(len(events))) or not all(re.search('[一-龥]',e[1]) for e in rows):
                raise ValueError('Each English id needs one Chinese translation')
            if not all(len(e)==2 and type(e[0]) is int for e in rows):
                raise ValueError('Require one integer id and one translated line')
        except (IndexError,KeyError,TypeError,ValueError) as exc:
            # Split long batches early. Keep ordinary validation retries for short ones.
            if len(events)>=16:
                raise TranslationAlignmentError('Split misaligned translation') from exc
            raise ValueError(str(exc)) from exc
        return [dict(f=r['f'],text=t) for r,(_,t) in zip(events,rows)]
    try:
        return ask(folder,stage,'Translate each dance instruction to concise simplified Chinese. '
               'Keep screen-left as 画面左侧, preserve all details. Return {"lines":[[0,"..."]]} in order. '+encode(data),
               validate=check)
    except (ValueError,TranslationAlignmentError):
        if len(events)<=1:raise
        k=len(events)//2
        return translate(folder,events[:k],stage+'a')+translate(folder,events[k:],stage+'b')


def flags(t):
    problem=guard(t)
    if problem=='depth order' and re.search(r'in front of (?:the |your )?(?:chest|face|body|torso|waist|head|hips|abdomen)',t,re.I):
        return []
    return [problem] if problem else []


def proofread(folder,events,stills):
    """Shorten repeated states. Put high-resolution checks beside their own clause."""
    data=[]
    for i,e in enumerate(events):
        item=dict(id=i,action=e['text'])
        images=[q for q in stills if overlaps(e,q) and q['fact']!='unavailable']
        if images:
            item['still']=[q['fact'] for q in images]
        data.append(item)
    prompt="""Turn a mechanically worded choreography draft into detailed, natural English dance
directions. Keep an instruction for EACH id. Each should read smoothly after the previous one.
Keep every visible change including simultaneous actions, each distinct bend and release, returns,
toe tilts, wrist crossings, hand shapes, head, orientation and foot paths. Never add new motions.
Eliminate stale holds repeated from the previous line unless the hold is itself the action.
Avoid repeated 'keep', 'hold', 'screen-left' etc when the same hand or leg is unambiguous. Use
'that hand', 'the raised knee', 'the other arm' judiciously. A newly identified limb must be
screen-left or screen-right, never a bare anatomical label. Give concise complete imperative
sentences, ideally one per line. No semicolons, no shorthand. Use the terms knee and toe explicitly
for knee bends and toe tilts. Preserve distinct repeats rather than saying 'repeatedly'.
Some actions have an extra 'still' observation from a detailed close-up. For EACH one:
* Capture the direction of the fingertips and how they converge or diverge if the wrists cross.
  Retain BOTH details even if this lengthens the instruction. Omit which arm is nearer.
* A visible gap means fingers approach but remain apart. Overlap in the image never proves touch.
* In a turn, an elbow can stay raised while its wrist stays low. Correct the hand level from
  the still. Do not infer a rising or falling hand or duplicate the visible hand for an unseen one.
* If the still contradicts the text, repair only that attribute, using the still for static position,
  the sequence for movement. An isolated still cannot justify a new sequence.
Do not claim touching, pressing, gripping, weight, support, interlocking, clasping, palm orientation,
depth order, or identity of an occluded leg. When a gesture is visible describe its shape. Never
refer to the still. Output {"lines":[[0,"..."],[1,"..."]]} in original order, every id exactly once.
"""
    text=ask(folder,'flow',prompt+encode(data),validate=lambda r:read_lines(r,len(events)),think=True)
    return [dict(f=e['f'],text=t) for e,t in zip(events,text)]


def issues(e,source,stills):
    t=e['text']
    a=source['text']
    tags=flags(t)
    if re.search(r'\b(?:skirt|shirt|dress|fabric|sleeve|sleeves)\b',t,re.I):
        tags.append('remove garment descriptions')
    if re.search(r'\bfingers? (?:drawing|draw|come|coming) close',t,re.I) and not re.search(
            r'(?:fingers?|tips?) (?:meet|close|together|overlap|approach)',a,re.I):
        tags.append('invented finger action')
    if re.search(r'\b(?:knee|toe|heart|behind the head|overhead|wrist crossing)\b',a,re.I):
        for token in ('knee','toe','heart','behind the head','overhead','wrist crossing'):
            if token in a.lower() and token not in t.lower():
                tags.append('recover '+token+' if previously verified')
    if re.search(r'heel.*(?:toe tilt|toe up)',t,re.I):
        tags.append('a raised heel does not establish a raised toe')
    if re.search('(?:below|above) the (?:raised |bent )?(?:wrist|elbow)|hand.*lower back.*hand|hand.*hand.*lower back',t,re.I):
        tags.append('check hand level against still, do not duplicate a single visible hand')
    if any(q['region']=='body' and overlaps(e,q) for q in stills):
        tags.append('check facing and hand level against still, do not invent movement or a hidden arm')
    return tags


def patch(folder,events,review,stills):
    proposals=[]
    for i,(e,r) in enumerate(zip(events,review,strict=True)):
        needs=issues(e,r,stills)
        if needs:
            proposals.append(dict(id=i,issues=needs,line=e['text'],observed=r['text'],
                        stills=[q['fact'] for q in stills if overlaps(e,q) and q['fact']!='unavailable']))
    if not proposals:return events
    prompt="""Fix only the indicated issues in each line of English dance instructions.
Read the observed source for missing details, never transfer unsupported detail from it.
For a turn, a still only supports static positions, do not describe a second arm unless visible.
Keep the observed motion of the elbow separate from the wrist position. Keep every other
verified action including movements during a hold. If an unsupported attribute has to go,
delete that attribute without introducing a substitute action. No statement about weight,
physical contact, palm facing, clothing, or depth order. A toe lift is different from a heel lift.
Use an imperative verb. For a side use screen-left or screen-right. No notes.
Return {"lines":[[id,"corrected sentence"]]} using the exact supplied ids in order.
"""
    def validate(x):
        if [i for i,t in x['lines']]!=[p['id'] for p in proposals]:
            raise ValueError('Preserve supplied ids')
        for (i,t),p in zip(x['lines'],proposals):
            sentence(t)
            tests=flags(t)
            if re.search(r'\b(?:skirt|sleeves?|dress|fingers drawing close)\b',t,re.I):
                tests.append('unneeded extra detail')
            if tests:raise ValueError(f'line {i} remove '+','.join(tests))
        return x['lines']
    try:
        changes=ask(folder,'patch',prompt+encode(proposals),validate=validate)
    except ValueError:
        save(folder/'unresolved.json',proposals)
        return events
    out=[e.copy() for e in events]
    for i,text in changes:
        out[i]['text']=text
    return out
