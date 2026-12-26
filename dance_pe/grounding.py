"""Targeted, caption-blind checks after all English edits. Coordinates are image-relative."""
import re
import numpy as np
from . import model, vision

ARM = re.compile(r'\b(rais(?:e|ing)|lift(?:ing)?|lower(?:ing)?|drop(?:ping)?) (?:the |your )?screen-(left|right) (arm|hand|fist|wrist)\b', re.I)
FACING = re.compile(r'\b(?:fac(?:e|ing)|turn (?:the )?(?:torso|body) (?:to|toward)) (?:the )?screen-(?:left|right)\b|screen-(?:left|right) profile\b', re.I)
AFTER = re.compile(r'\bscreen-(left|right) (?:hand|arm|fist|wrist) (drops|lifts|rises|lowers|raises)\b', re.I)
ACROSS = re.compile(r'\bscreen-(left|right) (?:arm|hand|fist|wrist)\b([^,.]{0,63})\b(?:to|toward) screen-(left|right)\b', re.I)
FAN = re.compile(r'\b(?:open|unfold|spread) (?:the |a )fan\b(?! of)', re.I)


SWEEP = re.compile(r'\bSweep the screen-(left|right) arm (?:horizontally )?across the (?:chest|torso|body) to point screen-(left|right)',re.I)


def opposite_sweep(text,x):
    # Reject a side label only when the other arm travels across the body, while
    # the claimed arm remains near its shoulder in X and both elbows are tracked.
    m=SWEEP.search(text)
    if not m or m[1]==m[2] or len(x)<3:
        return False
    gap=x[:,5,0]-x[:,2,0]
    if not (np.all(abs(gap)>60) and np.all(gap*gap[0]>0) and np.isfinite(x[:,2:8]).all()):
        return False
    scale=float(np.median(abs(gap)))
    s=2 if (m[1].lower()=='left')==(gap[0]>0) else 5
    o=7-s
    reach=(x[:,o+2,0]-x[:,o,0])*(1 if m[1].lower()=='left' else -1)
    return (max(abs(x[:,s+2,0]-x[:,s,0]))<.4*scale and
            reach[0]-reach[-1]>.65*scale and abs(reach[0])<.35*scale and
            np.all(np.diff(reach)<.1*scale) and reach[-1]<-.70*scale and
            np.max(np.linalg.norm(np.diff(x[:,2:8],axis=0),axis=-1))<scale and
            np.max(abs(x[:,o+1,0]-x[:,o,0]))<.5*scale)


def risks(event, review, english, xy):
    """Find inconsistencies, never infer an anatomical side from a wrist coordinate."""
    a,b=event['f']
    if review['f']!=event['f']:
        raise ValueError('Review time mismatch')
    t=event['text'].lower()
    src=review['text'].lower()
    eng=english.lower()
    result=[]
    if 'thumb' in src and 'thumb' in eng and 'thumb' not in t and 'index' in t and 'index' not in eng:
        result.append('digit substitution')
    if re.search(r'\bcurl (?:the |both )?hands into fists',t) and all(
            re.search(r'\b(?:hold|keep)\b.{0,35}\bfists',s) for s in (src,eng)):
        result.append('hold vs transition')
    if FAN.search(t):
        result.append('prop state')
    if re.search(r'\btap (?:the )?screen-\w+ foot\b',t):
        result.append('foot contact')
    if a>=b:
        return result
    x=xy[a:b+1]
    sizes=np.linalg.norm(x[:,[2,5]]-x[:,[8,11]],axis=-1)
    sizes=sizes[np.isfinite(sizes)]
    if not sizes.size or np.median(sizes)<95:
        return result
    scale=float(np.median(sizes))
    gap=(x[:,5,0]-x[:,2,0])/scale
    if 'wide stance' in t or 'stand wide' in t:
        width=abs(x[:,10,0]-x[:,13,0])/scale
        if width[0]-width[-1]>.45 and width[-1]<.72*width[0] and not re.search(r'\b(close|narrow|together|inward|draw|bring)\b',t):
            result.append('stance change')
    facing=list(FACING.finditer(t))
    if facing and not re.search(r'\b(?:from|through) (?:a |the )?(?:screen-|facing)',t):
        offset=(x[:,0,0]-np.mean(x[:,[2,5],0],axis=1))/scale
        sign=1 if 'right' in facing[-1][0] else -1
        if np.all(offset[-2:]*sign<-.105):
            result.append('torso vs head')
    if opposite_sweep(t,x):
        result.append('opposite sweep')
    for m in AFTER.finditer(t):
        if stable_y(x,m[1])==('up' if m[2] in ('drops','lowers') else 'down'):
            result.append('secondary wrist')
    for m in ACROSS.finditer(t):
        if re.search('finger|trunk|torso turns|while|other|head|palm',m[2]):
            continue
        if not np.all(abs(gap)>.36) or not np.all(gap*gap[0]>0):
            continue
        s=2 if (m[1]=='left')==(gap[0]>0) else 5
        wrist=x[:,s+2,0]
        rel=wrist-x[:,s,0]
        sign=1 if m[3]=='right' else -1
        if ((rel[-1]-rel[0])*sign<-.28*scale and (wrist[-1]-wrist[0])*sign<-.24*scale
                and np.all(np.diff(rel)*sign<.06*scale)):
            result.append('horizontal path')
    for m in ARM.finditer(t):
        tail=t[m.end():].split('.')[0]
        if re.match(' off ',tail) or re.search(r'\bthen (?:lower|raise|lift|drop)',tail):
            continue
        if np.nanmax(gap,initial=-1)>.18 and np.nanmin(gap,initial=1)<-.18:
            result.append('turn identity')
            continue
        if not (np.all(abs(gap)>.36) and np.all(gap*gap[0]>0)):
            continue
        shoulder=2 if (m[2]=='left')==(gap[0]>0) else 5
        y=x[:,shoulder+2,1]/scale
        rel=y-x[:,shoulder,1]/scale
        sign=-1 if m[1].startswith(('rai','li')) else 1
        if (rel[-1]-rel[0])*sign<-.23 and (y[-1]-y[0])*sign<-.2:
            result.append('vertical path')
        elif np.ptp(rel)>.42 and max(rel.max()-max(rel[0],rel[-1]),min(rel[0],rel[-1])-rel.min())>.24:
            result.append('reversal')
    for m in re.finditer(r'screen-(left|right) arm\b[^,.]{0,85}\bopens? wider',t):
        if np.all(abs(gap)>.36) and np.all(gap*gap[0]>0):
            s=2 if (m[1]=='left')==(gap[0]>0) else 5
            delta=((x[-1,s+2]-x[-1,s])-(x[0,s+2]-x[0,s]))/scale
            if delta[0]*(1 if m[1]=='right' else -1)<-.12 and abs(delta[1])>.32:
                result.append('outward path')
    return list(dict.fromkeys(result))


def questions(topics):
    fields={}
    if 'horizontal path' in topics:
        fields.update(left_path='left right steady',right_path='left right steady')
    if set(topics)&{'secondary wrist','vertical path','turn identity','outward path','reversal','foot contact'}:
        fields.update(left_wrist='up down steady up_down down_up',right_wrist='up down steady up_down down_up')
    if set(topics)&{'turn identity','torso vs head','outward path'}:
        fields.update(chest_end='left right front back',nose_end='left right front back')
    if 'prop state' in topics:
        fields.update(fan='unfolds rotates steady')
    if 'stance change' in topics:
        fields.update(stance='narrows widens steady')
    if 'hold vs transition' in topics:
        fields.update(fists='form hold release')
    if 'foot contact' in topics:
        fields.update(moving_foot='inward outward steady')
    if 'opposite sweep' in topics and 'left_wrist' not in fields:
        fields.update(left_wrist='up down steady up_down down_up',right_wrist='up down steady up_down down_up')
    return fields


def vote(folder,frames,f,topics,mirror):
    """Use the same request for both views, without the cue or the pose prediction."""
    from PIL import ImageOps
    a,b=f
    fields=questions(topics)
    class Reflected:
        def __getitem__(self,i):
            return ImageOps.mirror(frames[i])
    images=vision.view(Reflected() if mirror else frames,a,b,width=440)
    prompt="""Classify only the listed properties in these consecutive frames. Use IMAGE coordinates.
Left is the L border. Right is the R border. Never use anatomical left/right.
Wrist: track from shoulder on that image side at start via elbow. Compare wrist to shoulder.
Report motion, not location. If already raised and coming down choose down. If identity is lost
choose unknown. Chest_end: where the breastbone points in the last frame, using garment front,
hips and shoulders. Do not use head or gaze. Nose_end is separate. Use front/back for mainly
frontal/back views, left/right for profile or strongly angled. Fan unfolds ONLY if ribs radiate
apart around hinge. Edge becoming broad by turning is rotates. Stance is ankle separation.
Moving foot goes inward if approaching the other foot. Fists already closed then opening = release.
Reply with exactly one JSON key per entry below. Values are single choices separated here by spaces.
Unknown is always allowed. Never guess.
""" + model.encode(fields)
    def validate(x):
        if not all(x[k] in (v+' unknown').split() for k,v in fields.items()):
            raise ValueError('Choose listed labels or unknown')
        return {k:x[k] for k in fields}
    return model.ask(folder,'vote31F'+str(a),prompt,images,validate)


def unmirror(labels):
    opposite={'left':'right','right':'left','left_wrist':'right_wrist','right_wrist':'left_wrist','left_path':'right_path','right_path':'left_path'}
    return {opposite.get(k,k):opposite.get(v,v) for k,v in labels.items()}


def stable_y(x,side):
    """Direction only on continuous tracks. Require agreement in body and image space."""
    gap=x[:,5,0]-x[:,2,0]
    if len(x)<2 or not (np.all(abs(gap)>60) and np.all(gap*gap[0]>0)):
        return None
    s=2 if (side=='left')==(gap[0]>0) else 5
    chain=x[:,s:s+3]
    scale=np.median(np.linalg.norm(x[:,s]-x[:,s+6],axis=1))
    if not np.isfinite(chain).all() or not scale>95:
        return None
    if np.linalg.norm(np.diff(chain,axis=0),axis=-1).max()>.68*scale:
        return None
    y=chain[:,2,1]
    rel=y-chain[:,0,1]
    for sign,label in ((1,'down'),(-1,'up')):
        if all((v[-1]-v[0])*sign>.20*scale and min(sign*np.diff(v))>-.045*scale for v in (y,rel)):
            return label
    return None


def constrain(text,review,x,topics,first,second):
    """No model-written text. Edits have fixed semantics and retain unrelated clauses."""
    t=text
    def agree(k,value):
        return first.get(k)==second.get(k)==value

    if topics==['digit substitution']:
        # Only recover a thumbs-up tied to a specific hand in the visual review.
        m=re.search(r'\b(while |and )?(?:keeping |holding )?(?:the )?screen-(left|right) thumbs-up\b',review,re.I)
        if (m and 'index' not in review.lower() and not re.search(r'\b(?:then|next)\b',review,re.I)
                and not re.search(r'\b(?:foot|feet|knee|leg|head|turn|step|hip|trunk|elbow|shoulder)\w*\b', t+' '+review,re.I)
                and set(re.findall(r'screen-\w+',t))==set(re.findall(r'screen-\w+',review))):
            # Preserve the reviewed concurrent motion, dropping an unsupported static modifier.
            t=re.sub(r'\bthumbs-up (?:steady|fixed|static)\b','thumbs-up',review,flags=re.I)
            t=t.replace('thumbs-up at the chest','thumb extended in front of the torso')
            t=re.sub(r', opening the palm,',',',t) if np.any(x[:,[4,7],0]<25) or np.any(x[:,[4,7],0]>679) else t
    if 'horizontal path' in topics:
        def retract(m):
            side=m[1].lower()
            key=side+'_path'
            votes=(first.get(key),second.get(key))
            if len(list(ACROSS.finditer(text)))!=1 or m[3] in votes or any(v in (None,'unknown') for v in votes):
                return m[0]
            # An opposite translation does not imply a new endpoint.
            if m[3]!=side and m[2]:
                return 'Draw the screen-'+side+' arm back from across the '+m[2]
            return 'Draw the screen-'+side+' arm inward'
        t=re.sub(r'Extend the screen-(left|right) arm (?:horizontally across the (?:front of the )?(torso|chest) toward|outward to) screen-(left|right)',retract,t)
    if 'secondary wrist' in topics:
        def secondary(m):
            side=m[1].lower()
            path=stable_y(x,side)
            if path=='up' and m[2].lower() in ('drops','lowers') and 'up' in (first.get(side+'_wrist'),second.get(side+'_wrist')):
                return m[0][:m.start(2)-m.start()]+'rises'
            return m[0]
        t=AFTER.sub(secondary,t).replace('rises low and open','rises open')
    if 'opposite sweep' in topics and opposite_sweep(t,x):
        def reverse(m):
            return 'Sweep the screen-'+m[2]+' arm across the torso toward screen-'+m[1]+', keeping the other hand low'
        # Only replace the paired clause. Do not change unrelated screen directions.
        m=SWEEP.search(t)
        tail=', tuck the screen-'+m[2]+' arm behind the back'
        if t[m.end():].startswith(tail) and 'up' in (first.get(m[2]+'_wrist'),second.get(m[2]+'_wrist')):
            t=t[:m.start()]+reverse(m)+t[m.end()+len(tail):]
    if 'foot contact' in topics:
        dist=abs(x[:,10,0]-x[:,13,0])
        if agree('moving_foot','inward') and dist[0]-dist[-1]>30:
            t=re.sub(r'\bTap the (screen-\w+) foot beside the (screen-\w+) leg',
                     r'Draw the \1 foot inward toward the \2 leg',t)
            t=re.sub(r'\bTap the (screen-\w+) foot outward[^,.]*, then return it inward',
                     r'Draw the extended \1 foot inward',t)
            if all(agree(side+'_wrist','steady') for side in ('left','right')) and all(
                    np.ptp(x[:,w,1])<24 for w in (4,7)):
                t=t.replace('bringing both arms up with bent elbows','keeping both elbows bent')
        t=re.sub(r'\b([Tt])ap (the screen-(?:right|left) foot) forward on its toe',
                 lambda m:('Reach' if m[1]=='T' else 'reach')+' '+m[2]+' forward',t)
    if 'prop state' in topics and not agree('fan','unfolds'):
        t=re.sub(r'\b(?:Open|Spread|Unfold) the fan(?: open)? into a [^,.]*? shape (?:held )?',
                 'Hold the fan ',t)
        t=t.replace('Hold the fan at the raised arm','Keep the fan raised').replace('above the head by the','above the head with the')
        t=t.replace('Open the fan and extend it','Extend the fan')
    if 'hold vs transition' in topics and agree('fists','hold'):
        t=re.sub('Curl (?:the |both )?hands into fists','Start with both hands in fists',t)
    if 'stance change' in topics and 'narrows' in (first.get('stance'),second.get('stance')):
        width=abs(x[:,10,0]-x[:,13,0])
        if np.isfinite(width).all() and np.max(np.diff(width))<10:
            t=re.sub(r'maintaining a wide stance(?: with the screen-\w+ toe (?:lifted|down))?',
                     'drawing the feet closer together',t)
            t=t.replace('in the wide stance.', 'in a wide stance, then draw the feet closer together.')
        if agree('stance','narrows'):
            t=t.replace('landing back into a wide stance.', 'landing wide before drawing the feet closer together.')
    if 'outward path' in topics:
        def outward(m):
            side=m[1]
            if stable_y(x,side)=='down' and 'down' in (first.get(side+'_wrist'),second.get(side+'_wrist')) and 'up' not in (first.get(side+'_wrist'),second.get(side+'_wrist')):
                return 'Lower the screen-'+side+' arm and draw it slightly inward'
            return m[0]
        t=re.sub(r'Rotate the screen-(left|right) arm [^,.]*?as it opens wider to the side',outward,t)
    if 'vertical path' in topics:
        for m in ARM.finditer(text):
            side=m[2].lower()
            path=stable_y(x,side)
            if path is None or path==('up' if m[1].lower().startswith(('rai','li')) else 'down'):
                continue
            paths=(first.get(side+'_wrist'),second.get(side+'_wrist'))
            if all(v in (path,'steady') for v in paths):
                if t==text and text[m.end():]=='.' and m[1].lower() in ('raise','lift','drop','lower'):
                    verb='lift' if path=='up' else 'lower'
                    t=t[:m.start()]+(verb.capitalize() if m[1][0].isupper() else verb)+t[m.end(1):]
                elif path=='up' and text[m.end():].startswith(' to the waist,'):
                    t=t.replace(m[0]+' to the waist,','Lift the screen-'+side+' '+m[3]+' from waist level,')
    if 'torso vs head' in topics:
        # A head offset only triggers inspection. Never turn it into a new chest direction.
        if agree('chest_end','back'):
            t=re.sub(r'Pivot the torso to face screen-(?:left|right)', 'Keep the back turned toward the viewer',t)
        if first.get('chest_end')!=second.get('chest_end'):
            t=re.sub(r'\bTurn to (?:left|right) profile facing screen-(?:left|right)\.', 'Turn into profile.',t)
            t=re.sub(r'Rotate the torso into a screen-(?:left|right) profile', 'Turn the torso to the side',t)
            t=re.sub(r'as the torso turns to face screen-(?:left|right)', 'as the torso turns',t)
    return t


def check(folder,frames,xy,events,review,english):
    """Keep a separate unresolved-attribute marker. No event or numeric trace is removed."""
    from .editor import flags
    out=[]
    log=[]
    for source,r,eng in zip(events,review,english,strict=True):
        e=source.copy()
        out.append(e)
        topics=risks(e,r,eng,xy)
        if not topics:
            continue
        a,b=e['f']
        record=dict(f=e['f'],topics=topics,before=e['text'])
        first,second={},{}
        if questions(topics):
            try:
                first=vote(folder,frames,e['f'],topics,False)
                second=unmirror(vote(folder,frames,e['f'],topics,True))
            except (model.InspectionError,ValueError):
                record['unavailable']=True
        new=e['text'] if record.get('unavailable') else constrain(
            e['text'],r['text'],xy[a:b+1],topics,first,second)
        if 'digit substitution' in topics and new!=e['text'] and not re.search(
                r'screen-(?:left|right) (?:hand (?:in |with )?(?:a )?)?thumbs?-up',eng,re.I):
            new=e['text']
        if new!=e['text'] and (flags(new) or not new.strip()):
            record['rejected']=True
            new=e['text']
        record.update(original_view=first,reflected_back=second,after=new)
        e.update(text=new,grounding_risks=topics,needs_review=True)
        log.append(record)
    model.save(folder/'grounding.json',log)
    return out
