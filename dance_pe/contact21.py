"""Independent positive evidence for contact, hand crossing, props and body rotations."""
import re
from . import model, vision
from .execution import ordered
from .model import encode,save

CROSS=re.compile(r'\bcross(?:es|ed|ing)?\b',re.I)
LINK=re.compile(r'\b(?:clasp\w*|join\w*|lock(?:ed|ing)?|interlock\w*|clap\w*|heart|meet\w*)\b',re.I)
PROP=re.compile(r'\b(?:grip\w*|grasp\w*|grab\w*|carry\w*|hold\w*|draw\w*|catch\w*)\b.{0,45}\b(?:prop|object|ball|cloth|sleeve|ribbon|fabric|umbrella|handle|shaft|toy|parasol|scarf|fan|doll|stick|pole|wand|sword|hat|bag|bottle|flower|skirt|rope|veil|towel)\b',re.I)
PAIR=re.compile(r'\b(?:hands|palms|arms|wrists|forearms|fingers|elbows|fists)\b',re.I)
ROTATE=re.compile(r'\b(?:rotat\w* (?:the )?(?:torso|chest|body)|(?:torso|chest|body) (?:\w+ ){0,2}rotat\w*|rotation|full turn|pirouett\w*|spin(?:s|ning)?|turn\w* (?:the |her |his )?(?:body|torso|chest|back)|back (?:facing|to) the camera)\b',re.I)

def types(text):
    out=set()
    for clause in re.split('[.;]',text):
        if (PAIR.search(clause) and (CROSS.search(clause) or LINK.search(clause))) or re.search(r'\b(?:heart|clasp\w*|clap\w*)\b',clause,re.I):
            out.add('hands')
        if PROP.search(clause):
            out.add('object')
        if ROTATE.search(clause):
            out.add('torso')
    return sorted(out)


def groups(events):
    """At most 15 RGB frames per request. Include adjacent context for one-frame cues."""
    work=[]
    for e in events:
        if not e.get('include_in_caption',True):
            continue
        a,b=e['f']
        what=types(e['text'])
        if not what:
            continue
        ids=set([a,b,(a+b)//2])
        if a==b:
            ids.update([max(0,a-1),min(80,b+1)])
        if b-a>=7:
            ids.update([(3*a+b)//4,(a+3*b)//4])
        work.append((a,b,what,ids))
    batches=[]
    for a,b,what,ids in work:
        if not batches or len(ids | batches[-1][1])>15:
            batches.append(([],set()))
        batches[-1][0].append([a,b,what])
        batches[-1][1].update(ids)
    return [(rows,sorted(ids)) for rows,ids in batches]

BLIND="""You are measuring visible body landmarks, not captioning a dance. Study the principal moving person in numbered frames. L is screen-left, R screen-right as the viewer sees them. Do not follow a bystander. Some frames are nonconsecutive. Treat each requested frame range independently. Report ONLY the requested fields. Do not infer unseen movement. Return {"observations":[{"first":integer,"facts":"brief concrete English evidence for this range"}]}.
hands: Locate BOTH wrists separately at that instant. Report which hand is higher and where relative to the face/chest. Are the wrists clearly separate, close, or overlapping? If separate, note if both move the SAME way. Mark crossing ONLY if the forearms visibly form an X or wrist order reverses. Overlap alone does not establish clasping. If a finger outline is clear describe the shape, otherwise do not infer a named gesture.
object: Track the two hands independently. Locate any object and decide if it is moving with a hand or stationary on the ground or part of clothing. Which hand, if any, visibly holds it? Report both hand positions. Do not guess gripping from proximity.
torso: Report orientation of the chest at the start and end, and whether front, profile or back can be seen in between. Identify the initial turn direction in image coordinates if clear. Ignore cloth and hair motion.
Each facts string must say what is directly visible, identify any occlusion and include the relevant frame numbers. Avoid describing other body parts. Requests [first,last,fields] follow.
"""
PATCH="""You are a conservative English copy editor checking specific dance predicates against independent frame measurements. Each row gives start, end, allowed focus, original text, measurements. You may ONLY repair a contradiction or unverified specific contact, object manipulation, hand crossing, named hand sign, or body turn in the corresponding field. Never edit unrelated actions. If a clasp, finger sign, wrist crossing, grip, prop interaction or full rotation is not supported, preserve the visible hand path and body position without claiming that extra detail. If the hands sweep together to one side, do not say they meet, cross or face each other. Preserve timing, hand height and all supported details. Preserve correct crossings or contacts when directly supported. Do not invent contact, props, body parts, sides, turns or actions. Keep directions consistent with screen coordinates. No comments, negations, uncertainty wording or frame numbers inside new text.
Return {"edits":[{"first":integer,"kind":"contact|object|turn|cross","old":"EXACT minimal contiguous quoted span","new":"grammatically fitting replacement","why":"short measurement-based reason with frame number"}]}. Only local edits, not a whole new caption. If a false positive is repeated, edit EACH occurrence. Include the surrounding verb if required for grammar. If the original statement is supported do nothing.
"""

def observe(frames,folder,events):
    def check(job):
        rows,ids=job
        imgs=[vision.view(frames,i,i,width=560)[0] for i in ids]
        def parse(x):
            items=x['observations']
            if not isinstance(items,list) or not all(isinstance(t,dict) and type(t.get('first'))==int and isinstance(t.get('facts'),str) for t in items):
                raise ValueError('Need observations with first integer and facts text')
            return items
        obs=model.ask(folder,'v21measure'+str(rows[0][0]),BLIND+encode(rows),imgs,parse,True)
        return [dict(first=a,last=b,fields=fields,frames=[f for f in ids if a<=f<=b],
                     facts=' '.join(z['facts'] for z in obs if z['first']==a))
                for a,b,fields in rows]
    evidence=[s for seq in ordered(check,groups(events)) for s in seq]
    save(folder/'measure21.json',evidence)
    return evidence


def propose(folder,events,evidence):
    text={e['f'][0]:e['text']for e in events}
    rows=[[e['first'],e['last'],e['fields'],text[e['first']],e['facts']]for e in evidence if e['facts']]
    if not rows:
        return []
    def parse(x):
        if not isinstance(x['edits'],list):
            raise ValueError('edits array required')
        return x['edits']
    return model.ask(folder,'v21contact',PATCH+encode(rows),validate=parse,think=True)
