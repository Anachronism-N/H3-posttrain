"""PE-Lite 2. Independent region readings precede one grounded reconstruction.
No model may rewrite a fused movement or change a side afterwards.
"""
import re
import numpy as np
from . import model, motion, vision, pipeline, editor, lite, detail_guard
from .execution import ordered
from .model import save, encode

BANDS = ((0,13),(14,26),(27,40),(41,53),(54,67),(68,80))
BASE = """Study consecutive numbered frames of one dancer at 16 fps. Find the principal moving person and stay with them. Ignore shadows, reflections and bystanders. L at the left edge and R at the right edge refer to the actual image, never the performer's anatomical left or right. Describe sides as screen-left or screen-right only. Track an arm from its starting shoulder, a leg from its starting hip. A wrist crossing the middle does NOT change the arm's identity. If a side is ambiguous, name a visible landmark or omit the side. Do not guess hidden details or complete an action beyond the last frame.
Read the FIRST, intermediate and LAST positions. Report a short change even if it is reversed a moment later. Split distinct repeats and returns. Use simultaneous overlapping ranges if helpful. No extrapolation through cuts. Report only visual facts with concise specific English. Use absolute printed frame numbers, inclusive. Output JSON {"events":[{"f":[start,end],"text":"..."}]}. Empty list if no relevant part is visible.
"""
FOCUS = {
    'upper': """Inspect head and upper body. Track face turns and tilt separately from trunk orientation, shoulder tilt and torso bends. Track elbows separately from wrists. For each hand follow the local path, endpoint relative to head, face, shoulder or waist, wrist bend, open or curled hand, which way the fingertips point. Only include palm direction if the surface can be identified. Distinguish sweeping past a landmark from stopping there. Separate cloth or a moving prop from the hand and describe its path where relevant. Do not infer contact from overlap or a body turn from an occluded face.""",
    'lower': """Inspect the action from hips through feet and its timing relative to the upper body. Track each knee, ankle and visible foot. Note briefly flexing then straightening, changes in level, travel, relative spacing, leg height and its peak relative to the body, foot orientation and the end of a step or landing. Include shifting hips and turning through profile or back if clear. Check whether one leg moves while another holds. Avoid depth, support or contact claims without direct evidence. If cropped out, report only what is visible, including torso changes instead if needed."""}


def observe(frames, folder):
    def one(item):
        mode, (a,b) = item
        # Only target frames, no confusing boundary frames in the two independent readings.
        images = vision.view(frames, a, b, width=400 if mode=='upper' else 352)
        q = BASE + FOCUS[mode] + f' Only F{a} through F{b}.'
        obs = model.ask(folder, 'v2'+mode+str(a), q, images, lambda x: vision.observed(x,a,b))
        return [dict(e,focus=mode) for e in obs]
    return [r for part in ordered(one, [(m,ab) for ab in BANDS for m in FOCUS]) for r in part]


def screen_map(xy, a, b):
    """Map the two detector chains only if origins are consistently separated."""
    out = {}
    for limb,j,k in [('arm',2,5), ('leg',8,11)]:
        gap = xy[a:b+1,k,0] - xy[a:b+1,j,0]
        ok = np.isfinite(gap)
        if (ok.mean() < .8 or not ok[0] or not ok[-1] or
            np.any(gap[ok]*np.sign(gap[0]) < 45)):
            continue
        for i,side in ((j,'right'),(k,'left')):
            out[(side,limb)] = 'screen-'+('left' if (gap[0]>0)==(i==j) else 'right')
    return out


def projected(ms, xy, a, b):
    """Expose no anatomical labels. Keep timings and mark unstable mappings."""
    mapping = screen_map(xy,a,b)
    def clean(e):
        def name(match):
            side,part = match.groups()
            key = (side,'arm' if part in ('elbow','wrist','arm') else 'leg')
            return mapping.get(key,'one')+' '+part
        t = re.sub(r'(?<!-)\b(left|right) (arm|wrist|elbow|leg|ankle|knee)\b',name,e['text'])
        return [e['f'],t,bool(e['flags'])]
    return [clean(e) for e in pipeline.intersect(ms,a,b)]


def tracks(xy,a,b):
    # Quantized normalized observations, never a proof of depth or a contact.
    mapping=screen_map(xy,a,b)
    facts=[]
    for side,sh,hip in [('right',2,8),('left',5,11)]:
        for part,j in [('arm',sh),('leg',hip)]:
            label=mapping.get((side,part))
            if not label: continue
            chain=xy[a:b+1,j:j+3]
            usable=np.isfinite(chain).all((1,2))
            if usable.sum()<5:continue
            ids=np.flatnonzero(usable)
            dist=np.linalg.norm(np.diff(chain[ids],axis=0),axis=2)
            if (dist>180*np.diff(ids)[:,None]).any():continue
            p=chain[ids]
            u,v=p[:,0]-p[:,1],p[:,2]-p[:,1]
            norm=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
            if np.min(norm)<400: continue
            angle=np.degrees(np.arccos(np.clip((u*v).sum(1)/norm,-1,1)))
            if np.max(np.ptp(p[:,2],axis=0))<38 and np.ptp(angle)<17: continue
            pick=sorted({0,len(ids)-1,int(np.argmin(angle)),int(np.argmax(angle)),
                         int(np.argmin(p[:,2,1])),int(np.argmax(p[:,2,1]))})
            facts.append([label+' '+part,[[int(a+ids[i]),round(float(p[i,2,0])),round(float(p[i,2,1])),
                                            round(float(angle[i]))] for i in pick]])
    return facts


FUSE = """Write detailed English choreography directly from these consecutive 16 fps frames. Focus on the MAIN moving dancer, not an onlooker, shadow or reflection. First follow the frames in order. Independently verify the suggestions below. They can be wrong even where they agree. In multi-person shots ignore projected tracks unless they follow the performer. Printed L and R show SCREEN coordinates. Fix the arm or leg identity at its starting shoulder or hip. The left half of the picture is screen-left. Distinguish a limb's origin from its travel direction and its endpoint. Follow it through a crossing. Specify visible sides, never anatomical names. Use 'one arm', 'the higher hand', 'the bent leg' when the origin is ambiguous. Do not put two different arms on one side. For a turn track chest and shoulders independently of the head. Distinguish arm movement from trailing hair, sleeves or props. A pause or occlusion does not imply a turn.
Retain the small phases within continuous movement. At each reversal, peak, landing, release or repeat, mark a new interval. Separate entering a pose from holding it. Include simultaneous upper and lower body changes within each interval. Be precise about wrist height and path relative to face and trunk, elbow bend, readable finger direction, head tilt, torso, knee flexion AND release, foot path and spacing. Check the end of the interval again: where did each moving limb finish? Avoid inferred balance, emotion, weight, contact, hidden steps, unseen palm surfaces or depth order. No invented repetitions. Never turn a brief passing overlap into holding a pose. Do not narrate a movement through a shot cut. Mark a pure dissolve or cut as "Scene transition."
Use natural English imperatives. Keep each interval compact but include every distinct visible action. Preserve holds without artificial subdivision. No headings, commentary, frame IDs, coordinates or mention of video, draft, tracking, uncertainty or background. Each event starts at its first actual frame. Return JSON {"events":[{"f":[first,last],"text":"..."}]} with consecutive inclusive non-overlapping ranges covering the requested target, including holds, without gaps. Use surrounding frames only for context.
Independent upper and lower readings are hypotheses. MotionScript rows give interval, action, caution flag. Screen track rows give origin side, then [frame, wrist or ankle x increasing right, y increasing down, projected elbow or knee angle in degrees, larger means straighter] for selected instants. Use these as visual search hints only. Verify in RGB. Do not repeat numerical data."""


def evidence(ms,xy,hints,notes,a,b):
    return dict(upper=[[r['f'],r['text']] for r in pipeline.intersect(notes,a,b) if r['focus']=='upper'],
                lower=[[r['f'],r['text']] for r in pipeline.intersect(notes,a,b) if r['focus']=='lower'],
                motion=projected(ms,xy,a,b), tracks=tracks(xy,a,b),
                look_again=[[h['f'],h['signal']] for h in pipeline.intersect(hints,a,b)
                            if 'order' not in h['signal']])


def fuse(frames,folder,notes,ms,xy,hints,think=False):
    def window(ab):
        a,b=ab
        # One clean read of the original sequence plus the independent evidence.
        data=evidence(ms,xy,hints,notes,a,b)
        prompt=FUSE+f' TARGET F{a} through F{b}, inclusive. '+encode(data)
        images=vision.view(frames,a-2,b+2,width=400)
        def submit(use_thinking):
            return model.ask(folder,'v2fuse'+str(a),prompt,images,
                             lambda x:pipeline.sequence(x,a,b),use_thinking)
        try:
            events=submit(think)
        except ValueError as exc:
            # A malformed schema may persist through all four attempts. Only use
            # the same direct-mode generation after schema failures, never on
            # transport, cache integrity or media inspection errors.
            if not think or not str(exc).startswith('v2fuse'+str(a)+':'):
                raise
            events=submit(False)
            return events,dict(f=[a,b],evidence=data,fallback='direct_after_schema_failure')
        return events,dict(f=[a,b],evidence=data)
    packets=ordered(window,BANDS)
    return [e for group,_ in packets for e in group], [p for _,p in packets]


def guarded(event,proposal):
    # No reviewer is allowed to swap, delete or add action words or their order.
    source=event['text']
    t=detail_guard.restrict_flow(source,proposal)
    words=lambda s: re.findall(r"[\w'-]+",s.casefold())
    if [w for w in words(t) if w not in ('the','a','an')]!=[w for w in words(source) if w not in ('the','a','an')]:
        return source
    return t


def generate(row,p,folder,frames,notes,translate=False,think=False):
    ms=motion.english(row)
    hints,xy=motion.analyze(p)
    save(folder/'ms.json',ms)
    save(folder/'hints.json',hints)
    draft,records=fuse(frames,folder,notes,ms,xy,hints,think)
    pipeline.sequence(dict(events=draft),0,80)
    save(folder/'draft.json',draft)
    save(folder/'evidence2.json',records)
    lines=[[i,e['text']] for i,e in enumerate(draft)]
    proposals=model.ask(folder,'v2edit',lite.EDIT+encode(lines),
                        validate=lambda x: editor.read_lines(x,len(lines)))
    save(folder/'english.json',proposals)
    final=[]
    audit=[]
    for e,t in zip(draft,proposals,strict=True):
        text=guarded(e,t)
        a,b=e['f']
        marks=lite.risks(e,xy)
        flags=editor.flags(text)
        transition=e['text'].strip('. ').lower()=='scene transition'
        if transition:flags.append('scene transition')
        refs=[i for i,n in enumerate(notes) if pipeline.overlap(n['f'],a,b)]
        audit.append(dict(f=e['f'],draft=e['text'],proposal=t,final=text,
                          blocked=t!=text,english_changed=e['text']!=text))
        final.append(dict(f=e['f'],text=text,flags=flags,risks=marks,include_in_caption=not transition,
                    motion=[s['id'] for s in pipeline.intersect(ms,a,b)],blind=refs,
                    evidence=[i for i,r in enumerate(records) if pipeline.overlap(r['f'],a,b)],
                    crops=[],checks=[],correction=False))
    save(folder/'audit2.json',audit)
    save(folder/'limited.json',final)
    if translate:save(folder/'zh.json',editor.translate(folder,final))
    return dict(id=row['id'],split=row['split'],fps=16,model=model.NAME,pe='lite-2-thinking' if think else 'lite-2',
                video_sha256=row['video_sha256'],pose_sha256=row['pose_sha256'],
                caption=' '.join(e['text'] for e in final if e['include_in_caption']),events=final)
