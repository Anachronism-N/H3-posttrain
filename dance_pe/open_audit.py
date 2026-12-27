"""Experimental control only. Never apply these unrestricted model edits."""
from . import model, vision


def observe(folder, frames, f, topics):
    a,b=f
    questions=['Trace BOTH arms separately by shoulder and elbow at the start. Give wrist height and direction at start, changes, end. Describe visible hand shapes only if clear.']
    if 'prop state' in topics:
        questions.append('Does the prop change structure, merely rotate, or stay fixed? Check edges and shape.')
    if set(topics)&{'torso vs head','turn identity','outward path'}:
        questions.append('Track torso facing by chest, shoulders, hips and clothing separately from head and gaze. Report start and end facing. Avoid guessing profile sides.')
    if set(topics)&{'foot contact','stance change','hold vs transition','turn identity'}:
        questions.append('Track feet, ankle separation and leg paths. Treat contact, weight and depth as unknown.')
    prompt=f"""Independently inspect consecutive 16 fps dance frames. Only F{a} through F{b} inclusive count.
Adjacent frames are for identity only. Left/right always mean screen coordinates, never anatomy.
Label the arm by its originating shoulder. Follow the same chain through crossings. Report unknown
if identity is lost. Separate the initial state from changes WITHIN the interval.
{' '.join(questions)}
Return JSON {{"start":"English visible facts","path":"changes with frame numbers","end":"visible facts","uncertain":"unreadable details or none"}}."""
    def validate(x):
        return {k:_field(x[k]) for k in ('start','path','end','uncertain')}
    return model.ask(folder,'blind31F'+str(a),prompt,vision.view(frames,a-1,b+1,width=440),validate)


def _field(s):
    if not isinstance(s,str) or not s.strip() or len(s)>1800:
        raise ValueError('Use short strings')
    return s


def propose(folder, event, topics, observation):
    prompt="""Audit one English dance cue using an independent observation. The topics indicate
possible disagreements, NOT facts. Decide supported, conflict, or uncertain for the disputed
action. If supported or uncertain, edits must be empty. If conflict, supply minimal exact
substring replacements ONLY for contradicted actions. Keep unrelated clauses verbatim.
- Vertical path, reversal, outward path: follow the arm by its starting shoulder, distinguish
  an already raised arm, upward motion, a peak, and descent. Keep arm identities. Remove
  invalid destinations. Do not invent a replacement gesture or body part.
- Torso vs head: change ONLY the torso facing phrase if contradicted by clear chest/hip
  evidence. Never infer torso direction from nose or gaze. If side is ambiguous, keep the
  visible turn without a side. When rotating, keep the original shoulder's identity.
- Prop: a visible surface turning edge-on is rotation. Opening requires a structural change.
- Foot contact: replace tap with visible foot path. Correct concurrent arm rise only if static.
  Stance change: describe closing or widening without inferring toe contact or leg identity.
- Hold vs transition: distinguish fists already formed from curling them. Include clear release.
No new counts, side labels on limbs, contacts, depth, finger identity, or facing from gaze.
No frame numbers in edits. Keep grammar, English imperatives and specific supported details.
Return {"decision":"supported|conflict|uncertain","evidence":"short reason","edits":[{"old":"unique exact quote","new":"replacement"}]}.
""" + model.encode(dict(f=event['f'],topics=topics,source=event['text'],observation=observation))
    def parse(x):
        if x['decision'] not in ('supported','conflict','uncertain') or not isinstance(x['edits'],list):
            raise ValueError('Invalid decision or edits')
        if (x['decision']=='conflict')!=bool(x['edits']):
            raise ValueError('Edits only for conflict')
        _field(x['evidence'])
        for pair in x['edits']:
            if event['text'].count(_field(pair['old']))!=1 or not isinstance(pair['new'],str):
                raise ValueError('Quote exact unique spans')
        return x
    return model.ask(folder,'patch31F'+str(event['f'][0]),prompt,validate=parse)
