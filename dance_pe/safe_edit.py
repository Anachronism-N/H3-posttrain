"""Conservative PE3.2 postpass over PE3.1 events. All intervals are inclusive."""
import re
import numpy as np
from . import detail_guard, phases, grounding, editor, vision


def casing(old,new):
    return new[:1].upper()+new[1:] if old[0].isupper() else new


def vertical(text,x,info):
    """Only rewrite the matched predicate. Do not swap limb identities."""
    scale=info.get('torso_px')
    if not scale or not info.get('shoulder_order_stable'):
        return text
    def edit(m):
        verb,side,part,tail=m.groups()
        side=side.lower()
        arm=info['arms'].get(side,{})
        path=arm.get('vertical')
        s=2 if (side=='left')==(x[0,2,0]<x[0,5,0]) else 5
        y=x[:,s+2,1]
        rel=(y-x[:,s,1])/scale
        height=(y-x[:,0,1])/scale
        raising=verb.lower().startswith(('rai','li'))
        cont=verb.lower().endswith('ing')
        key='the screen-'+side+' '+part
        def phrase(start,end):
            return casing(verb,(start if not cont else end)+' '+key)
        if not np.isfinite(rel[[0,-1]]).all() or not np.isfinite(height[[0,-1]]).all():
            return m[0]
        if len(x)<3 and not (np.isfinite(rel).all() and abs(rel[-1]-rel[0])>.35
                              and np.max(height)<0):
            return m[0]
        # A vertical claim about a wrist need not be true of an elbow.
        if raising and re.match(r' (?:open )?(beside|near) (?:the )?(head|face)\b',tail,re.I):
            if np.isfinite(height).sum()>=3 and np.nanmax(abs(height))<.20 and np.nanmax(rel)<.03:
                return phrase('hold','holding')+tail
        if raising and path==['level'] and re.fullmatch(r' (?:high |straight )?overhead',tail,re.I) and np.max(height)<-.18:
            return phrase('hold','holding')+tail
        if not raising and path and len(path)==3 and path[0]=='down' and re.fullmatch(
                r' (?:across|along) the (?:body|torso|chest)',tail,re.I):
            return phrase('lower','lowering')+tail+(' and then lifting it again' if cont else ', then lift it again')
        if re.search(r'\bthen\b',text[m.end():].split('.')[0],re.I):
            return m[0]
        if not raising:
            return m[0]
        if (np.isfinite(height).all() and np.argmin(height) not in (0,len(x)-1)
                and height[0]-height.min()>.075 and height[-1]-height.min()>.28
                and re.fullmatch(r' to the (?:hat brim|forehead|temple)',tail,re.I)):
            return m[0]+(', then lower it' if not cont else ' and then lowering it')
        if not (rel[-1]-rel[0]>.20 and y[-1]-y[0]>.18*scale):
            return m[0]
        if path and len(path)==3:
            return m[0]
        if path is None and not (np.isfinite(rel).sum()>=2 and np.nanmin(np.diff(rel),initial=0)>-.12
                                 and np.max(np.abs(np.diff(x[:,s+1,1])))<.6*scale):
            return m[0]
        if re.fullmatch(r' (?:high )?(?:above the head|overhead)',tail,re.I):
            if height[0]<-.22:
                return phrase('lower','lowering')+' from overhead'
            if abs(height[0])<.22:
                return phrase('lower','lowering')+' from head level'
        if re.fullmatch(r' to shoulder height(?: so both frame either side of the head)?',tail,re.I) and abs(rel[0])<.15:
            return phrase('lower','lowering')+' from shoulder height'
        if re.fullmatch(r' to (?:the )?chest',tail,re.I) and .1<rel[0]<.63 and not cont:
            return phrase('start with','starting with')+' at chest height'
        if re.fullmatch(r' (?:open )?beside the (face|head)',tail,re.I) and abs(height[0])<.26:
            return phrase('keep','keeping')+tail
        if re.match(r' to shoulder height into a ',tail,re.I) and abs(rel[0])<.24 and not cont:
            return phrase('start with','starting with')+' near shoulder height'+tail.replace(' to shoulder height into a ',' in a ')+', then lower it'
        return m[0]
    # Stop at a simultaneous action. Never rewrite the rest of the sentence.
    pattern=grounding.ARM.pattern+r'([^.,;]*?)(?=[.,;]| (?:and|while|with|as|then) |$)'
    return re.sub(pattern,edit,text,flags=re.I)


def geometry(text,x,info,marks):
    scale=info.get('torso_px',0)
    if not scale:
        return text
    t=vertical(text,x,info)
    if t!=text:
        t=re.sub(r'(Start with the screen-\w+ fist at chest height and sweep it) horizontally',r'\1 down and',t)
        t=t.replace(' with blurred fingers','').replace(', then lower it with fingertips pointing up',' with fingertips pointing up, then lower it')
    if 'horizontal path' in marks:
        def sweep(m):
            side=m[1]
            arm=info['arms'].get(side,{})
            if arm.get('horizontal')==[side] and m[2]!=side:
                return 'drawing the screen-'+side+' arm back from across the torso'
            return m[0]
        t=re.sub(r'sending the screen-(left|right) arm across the torso toward screen-(left|right)',sweep,t)
    if 'hold vs travel' in marks:
        for side,other in [('left','right'),('right','left')]:
            arm=info['arms'].get(side,{})
            opp=info['arms'].get(other,{})
            if (arm.get('vertical')==['up'] and opp and
                 abs(arm['shoulder_relative_xy'][-1][1])<.3*scale and
                 max(abs(p[1]) for p in opp['shoulder_relative_xy'])<.2*scale):
                t=re.sub(r'Hold both arms extended horizontally at shoulder height',
                         f'Lift the extended screen-{side} arm toward shoulder height and keep the screen-{other} arm extended at shoulder height',t)
    if 'prop state' in marks and 'rotate' in t.lower():
        # A two-dimensional fan becoming wider does not establish unfolding.
        t=re.sub(r' to (?:open|unfold) the fan(?: toward the ceiling)?',' to turn the fan',t,flags=re.I)
        for side,arm in info['arms'].items():
            if arm['vertical']==['level']:
                t=t.replace(f'Raise the screen-{side} arm vertically', f'Keep the screen-{side} arm raised')
    if 'turn identity' in marks:
        # A shoulder swap makes arm identity unreliable. Keep the two simultaneous poses.
        t=re.sub(r'Hold the back of the torso facing the viewer, raise the screen-(?:left|right) arm',
                 'Hold one arm up',t)
        if t.startswith('Hold one arm up'):
            t=re.sub('let the screen-(?:left|right) hand','let the other hand',t)
        # Establish two *positions* only when both arms extend outwards on both ends.
        ends=x[[0,-1]]
        delta=ends[:,[4,7],0]-ends[:,[2,5],0]
        if np.all(delta.min(axis=1)<-.42*scale) and np.all(delta.max(axis=1)>.42*scale):
            def paired(m):
                if m[1]==m[2] or m[3]==m[4] or m[1]==m[3]:
                    return m[0]
                j=4 if (m[1]=='left')==(ends[-1,4,0]<ends[-1,7,0]) else 7
                if ends[-1,j,1]>=ends[-1,0,1]:
                    return m[0]
                return f'Reach one arm toward the upper screen-{m[1]} and stretch the other arm out to screen-{m[3]}'
            t=re.sub(r'Lift the screen-(left|right) arm toward the upper screen-(left|right) and stretch the screen-(left|right) arm out to the screen-(left|right)',paired,t)
    if 'torso vs head' in marks and not info.get('shoulder_order_stable'):
        # During a turn, use the visible final configuration without assigning identities.
        end=x[-1]
        if np.isfinite(end[[0,4,7]]).all() and min(end[4,1],end[7,1])<end[0,1]-.22*scale and max(end[4,1],end[7,1])>end[0,1]+.42*scale:
            t=re.sub(r'Sweep the arms up and across the head', 'Sweep one arm up over the head and the other down',t)
    if len(x)>=2 and np.isfinite(x[:,[10,13]]).all():
        gap=x[:,10,0]-x[:,13,0]
        if np.all(abs(gap)>.35*scale) and np.all(gap*gap[0]>0):
            for j,toe,heel in [(10,22,23),(13,19,20)]:
                side='right' if (j==10)==(gap[0]>0) else 'left'
                if not np.isfinite(x[:,[toe,heel]]).all():
                    continue
                if np.max(abs(x[:,heel,0]-x[:,j,0]))<.25*scale and np.all(x[:,heel,1]-x[:,toe,1]>.08*scale):
                    t=re.sub(rf'(screen-{side} leg (?:forward|to screen-{side})) with (?:the )?toe (?:pointed |pointed down |down )and (?:the )?heel lifted',
                             r'\1 with the toes lifted',t)
                if ('torso vs head' in marks and np.max(abs(np.diff(x[:,j,0])))<.08*scale
                        and x[-1,toe,1]-x[0,toe,1]>.035*scale):
                    t=t.replace(f'Extend the screen-{side} foot back with the toe pointed downward',
                                f'Lower the toes of the outstretched screen-{side} foot')
            # When the stance narrows, preserve the observable change without swapping legs.
            if len(x)>=3 and abs(gap[0])-abs(gap[-1])>.64*scale and np.max(np.diff(abs(gap)))<.12*scale:
                t=re.sub(r'\bextend (?:the )?screen-(?:left|right) leg out to the side(?=[.,;])',
                         lambda m:casing(m[0],'narrow the stance'),t,flags=re.I)
    if 'foot contact' in marks:
        # Keep the toe action. A tap needs both approach and release within the interval.
        def foot(m):
            side=m[1]
            j=10 if (side=='left')==(x[0,10,0]<x[0,13,0]) else 13
            z=x[:,j,1]
            toe=22 if j==10 else 19
            if not np.all(x[:,toe,1]-z>.09*scale):
                return m[0]
            if not np.isfinite(x[:,[10,13]]).all() or len(z)>5:
                return m[0]
            if len(z)>=3 and np.max(np.diff(z))<=.03*scale and z[0]-z[-1]>.14*scale:
                return casing(m[0],f'lift the screen-{side} foot with the toe pointing down')
            if len(z)<3:
                return casing(m[0],f'point the screen-{side} foot downward')
            return m[0]
        t=re.sub(r'\btap (?:the )?screen-(left|right) foot on (?:its )?toe(?: with (?:the )?heel lifted(?: before releasing it|, then release))?',foot,t,flags=re.I)
    return t


def check(events,xy,review,english,polished,flow,stills):
    """Return new dictionaries and an audit log. Inputs and evidence links are immutable."""
    result=[]
    audit=[]
    for e,r,t,q,l in zip(events,review,english,polished,flow,strict=True):
        a,b=vision.interval(e['f'])
        if any(v['f']!=e['f'] for v in (r,q,l)):
            raise ValueError('Stage time mismatch')
        info=phases.evidence(xy,e['f'])
        marks=phases.candidates(e,r['text'],t,info)
        before=e['text']
        if (not np.isfinite(xy[a:b+1,[10,13]]).any()
                and re.search(r'\b(?:foot|feet|toes?|heels?|legs?)\b',before,re.I)):
            marks.append('ankles unavailable')
        after=before
        # No rollback across a later independent correction. No invented hand attributes.
        if before==l['text'] and detail_guard.adds_detail(before,q['text']):
            marks.append('detail added in flow')
            local=[s for s in stills if s['region']=='hands' and a<=s['f'][0]<=b]
            if local and not editor.flags(q['text']):
                after=q['text']
                if any(not detail_guard.paired_hands(xy[s['f'][0]]) for s in local):
                    marks.append('unverified hand pair')
                # Avoid converting an unsupported finger relation into a new shape.
                after=re.sub(r' as loose fists\.$','.',after)
                after=re.sub(r', curling fingers into loose fists\.$','.',after)
                after=re.sub(r' while the screen-(?:left|right) hand moves out of view.*\.$','.',after)
        if after==before:
            after=geometry(before,xy[a:b+1],info,marks)
        if after!=before and (not after.strip() or editor.flags(after)):
            after=before
            marks.append('veto')
        item=e.copy()
        if after!=before and not marks:
            marks.append('trajectory conflict')
        if marks or after!=before:
            item['phase_risks']=marks or ['vertical check']
            item['needs_review']=True
            audit.append(dict(f=e['f'],before=before,after=after,marks=item['phase_risks'],evidence=info))
        item['text']=after
        result.append(item)
    return result,audit
