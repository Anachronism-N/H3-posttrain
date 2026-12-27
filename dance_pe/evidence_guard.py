"""PE 3.4. Verify disputed attributes against the target interval, not a suggested caption."""
import re
from collections import Counter
import numpy as np
from . import detail_guard, model, phases, vision
from .execution import ordered

HAND=r'\b(?:arm|elbow|forearm|hand|fist|finger|thumb|wrist|palm)s?\b'
FEET=r'\b(?:foot|feet|toe|heel|ankle|leg|knee|step|stance|lunge|jump)s?\b'
SHAPE=r'\b(?:fists?|fingers?|thumbs?|index|pinky|v-sign|fingertips?)\b'
TURN=r'\b(?:fac(?:e|ing)|profile|rotate|turn|torso|back view|viewer)\b'
LINK=r'\b(?:meet|join|overlap|cross|together|aligned|contact|loop|gap)\w*\b'
SIDE=r'\bscreen-(left|right) (?:raised |bent |open |extended )?(hand|arm|elbow|wrist|fist|foot|leg|knee|heel|toe)\b'
FAMILY={'upper':HAND,'lower':FEET,'trunk':r'\b(?:torso|trunk|head|hips?|waist|back|lean|arch)\b'}
def has(p,t):
    return bool(re.search(p,t,re.I))

def norm(t):
    return re.sub('[‐‑‒–—]','-',t)

def subject(t):
    return Counter(re.findall(SIDE,norm(t).lower()))

def risks(e,r,eng,x):
    t=norm(e['text'])
    source=norm(r['text'])
    marks=[]
    if subject(eng)!=subject(source):
        marks.append('english roles')
    if subject(t)!=subject(eng):
        marks.append('late roles')
    if detail_guard.adds_detail(t,source):
        marks.append('new detail')
    if has(r'\b(?:hold|keep|remain|stay)\b',source) and not has(r'\b(?:hold|keep|remain|stay)\b',t) and has(r'\b(?:lift|raise|lower|drop|curl|stand|step|turn)\b',t):
        marks.append('state vs transition')
    if any(has(p,source)!=has(p,t)for p in FAMILY.values()):
        marks.append('body coverage')
    if has(FEET,t) and not np.isfinite(x[:,[10,13]]).all():
        marks.append('missing ankles')
    if has(HAND,t) and (has(r'\b(?:meet|join|cross|together|align|across|thrust)\w*\b',t)
                         or has(r'\b(?:raise|lift|lower|drop)\w*\b',t) and has(r'head|face|chin|above',t)):
        marks.append('arm path')
    if has(SHAPE,t) and (has(r'point|spread|both|open|thumb|index',t) or len(x)<=3):
        marks.append('shape')
    if has(TURN,t) and has(r'fac(?:e|ing)|profile|rotate|turn|viewer',t):
        marks.append('facing')
    if e.get('phase_risks') or e.get('grounding_risks') or e.get('unresolved'):
        marks.append('previous risk')
    return marks


FIELDS={
    'feet':'visible hidden partial unknown',
    'scene':'single multiple dissolve cut unclear',
    'facing':'front back edge_left edge_right turning unclear',
    'fingers':'up down sideways mixed unclear',
    'hands':'open_both curled_both opening closing mixed unclear',
    'left':'held_high held_low rises falls dips_returns lifts_returns across_down across_up disappears unclear',
    'right':'held_high held_low rises falls dips_returns lifts_returns across_down across_up disappears unclear',
    'finish':'apart overlap one_visible hidden unclear',
}
OBS="""Inspect these consecutive 16 fps frames as a silent movie. No caption is given.
Describe only the main dancer. Report what is visible inside this exact interval. Do not complete
an action that has just begun. Inspect the first frame, changes, then last frame. If the scene
contains simultaneous ghosted images during a transition, label scene dissolve.
feet=visible only if BOTH feet can be localized and their shape seen. If feet concealed by a skirt
or outside the frame use hidden, even if you infer where they are. Facing refers to the chest,
not the face. Direction of fingers is separate from palm orientation. Use unclear for tiny hands.
For each wrist follow the arm from its shoulder at the FIRST frame. The shoulder nearer the LEFT
image edge (smaller horizontal pixel coordinate) owns the left wrist even after crossing. Do not
use anatomical terms. Trace the elbow separately from wrist. A raised elbow need not lift the hand.
finish describes separation of hands in the LAST frame. Do not force certainty.
Return JSON with one string from each list plus "start","change","end" (one short English
observation each, explicitly describe visible forearms, hand shape and torso changes).
"""
def observe(folder,frames,f):
    a,b=vision.interval(f)
    def check(o):
        if not all(isinstance(o[k],str) and o[k] in vs.split()for k,vs in FIELDS.items()):
            raise ValueError('Use exactly the listed choices')
        if any(not isinstance(o[k],str) for k in ('start','change','end')):
            raise ValueError('Three short observations needed')
        return o
    q=OBS+model.encode({k:v.split()for k,v in FIELDS.items()})
    return model.ask(folder,f'facts34F{a}',q,vision.view(frames,a,b,width=492),check)

def tasks(t,source,o,info):
    t=norm(t)
    questions={}
    for side in ('left','right'):
        if (has(rf'\b(?:raise|lift) (?:the )?screen-{side} (?:arm|hand)\b[^.;]*(?:chin|face|head)',t)
                and not info['arms'].get(side,{}).get('vertical') and o[side] not in ('rises','across_up')):
            questions['path_'+side]=f"Track ONLY the arm attached to the shoulder closest to image {side.upper()} edge in frame one. Compare the wrist height at start and end relative to nose. Is the HAND already high near face, then lowering even as elbow may rise? Use one of: starts_high_drops starts_high_stays rises_ends_high other unclear"
    if has(r'\b(?:fists?|fingers? pointing|thumbs?|index|pinky)\b',t) and (o['fingers']=='unclear' or o['hands'] in ('mixed','unclear') or info['f'][1]-info['f'][0]<=2):
        questions['shape']='Look only at clearly resolved fingers of both hands, ignore sleeves. Compare FIRST and LAST. Use one of: both_up both_down both_curled one_opens both_open mixed unclear'
    if o['feet']=='hidden' and has(r'\b(?:foot|toe|feet|heel|two-foot)\w*\b',t):
        questions['feet']='Which actual shoe/foot outlines are resolved (not inferred through clothing)? Use one of: neither one both unclear'
    if o['facing'] not in ('turning','back') and has(r'back (?:turns?|fac\w*) (?:to|toward)',t):
        questions['back']='Does the back of the chest actually rotate into view or does the spine arch back? Inspect shoulder line, not nose alone. Use one of: back_view arch_in_profile other unclear'
    if has(r'thrust|sweep (?:both |the )?hands downward',t):
        questions['push']='Consider BOTH wrists from start to finish compared to chest. Use one of: steady_in_front descend_then_push push_only rise_only other unclear'
    if has(r'\b(?:raise|lift) (?:both |the )?hands\b',t) and has(r'(?:hands (?:held |raised )?at|hold (?:the |both )?hands)',source):
        questions['state']='Do both hands travel up by at least the height of an eye-to-chin distance, or stay raised? Use one of: stay_raised rise other unclear'
    if has(r'\b(?:join|meet)\b',t) and o['finish']=='apart':
        questions['end']='At END are hands clearly separated with space, or overlapping? Use one of: apart overlap unclear'
    return questions

def probe(folder,frames,f,x,questions):
    if not questions:
        return {}
    a,b=f
    def validate(z):
        if not all(z[k] in q.split('Use one of: ')[1].split() for k,q in questions.items()):
            raise ValueError('Choose exactly one option per key')
        return {k:z[k] for k in questions}
    q="""Look closely at these consecutive video frames in chronological order. Do not predict the next pose.
Use image left and right, never the performer's. Return a JSON object with just one categorical answer per key.
Use unclear for occlusion, blur or insufficient evidence. """+model.encode(questions)
    crop=None
    if 'feet' not in questions:
        y=x[:,[2,3,4,5,6,7,8,11],1]
        if np.isfinite(y).any():
            crop=(0,max(0,int(np.nanmin(y))-235),704,min(1280,int(np.nanmax(y))+112))
    return model.ask(folder,f'local34F{a}',q,vision.view(frames,a,b,crop,width=704),validate,True)

def motion_questions(t,source,o):
    questions={}
    if has(r'\b(?:bend|lift|extend)\w*\b',t) and has(r'\b(?:legs?|knees?)\b',t) and subject(t)!=subject(source):
        questions['legs']='Watch the distance between the feet, body and knees from first to last. Use one of: draw_knees_in extend_out one_straight_one_bent held_stance other unclear'
    if (has(HAND,t) and has(HAND,source) and subject(t)!=subject(source)) or has(r'thrust|back turns|umbrella|fists at|\braise .*head height',t):
        questions['arms']='Compare the VISIBLE hands relative to torso from first to LAST. Ignore inferred motion behind fabric. Use one of: both_lower both_rise one_lowers one_rises hold other unclear'
        questions['elbow']='If only one arm is active compare the vertical height of that elbow relative to torso from first to last. Use one of: rises drops steady unclear'
    if has(r'\b(?:cross|step)\w*\b',t) and has(FEET,t):
        questions['cross']='Do the lower legs actually make an X during this window? Do not complete a step after the last frame. Use one of: cross apart converge_without_cross hidden unclear'
    return questions

def conflicts(t,source,o,info):
    # Check subject identity before using a skeleton, especially with a bystander.
    q={}
    if has(r'\b(?:crossed step|thrust|partner)\b',t+' '+source):
        q['person']='Where is the center of the moving dancer? Ignore stationary bystanders. Use one of: left_third right_third center unclear'
        q['others']='Is another real person also present (not a shadow or reflection)? Use one of: yes no unclear'
        q['crossing']='Is there a VISIBLE completed crossed footstep by the moving dancer? Use one of: yes no unclear'
    if has(r'\b(?:draw|pull|bring|bend)\b[^.,]*knees? (?:in|back)',source) and has(r'\bextend\b',t):
        q['shorten']='Compare leg reach in FIRST versus LAST frame only. Does the farthest-out foot move closer to the hip or farther away? Use one of: closer farther same unclear'
    if has('fists?',t) and info['f'][1]-info['f'][0]<=3:
        q['reach']='At the end does either forearm reach outward away from the shoulder toward the camera? Ignore any lateral sway of torso. Use one of: one_reaches both_reach neither unclear'
    if has('(?:back turns|arching|arch away)',t) and has('(?:lower|drop)',source):
        q['wrist']='Track the visible wrist relative to face. Use one of: moves_down moves_up stays unclear'
    return q

def detail(t,source,o):
    q=motion_questions(t,source,o)
    if q:q['feet']='Are both feet clearly visible? Use one of: yes no unclear'
    return q

def extra(t,source,o,info):
    q=conflicts(t,source,o,info)
    if q:q['feet']='Are both feet clearly visible? Use one of: yes no unclear'
    return q


def leg_inward(x):
    """Only authorize a side for a converging pair with one stationary ankle."""
    ankles=x[:,[10,13],0]
    if len(x)<2 or not np.isfinite(ankles).all():
        return None
    a,b=ankles[:,np.argsort(ankles[0])][[0,-1]]
    span=a[1]-a[0]
    if span<70 or abs(b[1]-b[0])>.45*span:
        return None
    i=int(np.argmax(abs(b-a)))
    if abs(b[1-i]-a[1-i])<.22*span and abs(b[i]-a[i])>.5*span:
        return ('left','right')[i]


def revise(t,source,english,x,info,o,p,d,c):
    """Bounded English edits. Never import the free-form observation as a replacement."""
    edits=[]
    uncertain=[]
    raw=t
    t=norm(t)
    source=norm(source)
    def patch(pattern,new,why):
        nonlocal t
        v,count=re.subn(pattern,new,t,count=1,flags=re.I)
        if count and v.strip() and v!=t:
            t=v.strip()
            edits.append(why)
    if o['scene'] in ('dissolve','cut'):
        return raw,[],['scene transition'],False

    # A different ankle may really be moving. Never undo a side correction on text alone.
    side=leg_inward(x)
    if side and subject(english)!=subject(source) and ('screen-'+side+' leg') in t.lower():
        if not has('in front of',source):
            patch(rf'(screen-{side} leg)(?: forward and)? inward to cross in front of (?:the )?(?:planted )?screen-\w+ leg',
                  r'\1 inward','remove unsupported depth, keep measured moving side')
    if o['finish']=='apart' and p.get('end')=='apart':
        patch(r'\blift (the screen-\w+ arm) (?:up )?to join (the (?:raised )?screen-\w+ arm)',
              lambda m:('Begin' if m.start()==0 else 'begin')+' lifting '+m[1]+
              (' from the side' if has(re.escape(m[1])+r' outward to the side',source) else '')+' toward '+m[2],
              'approach without contact')
    if p.get('state')=='stay_raised' and o['left']==o['right']=='held_high':
        patch(r'\b(?:raise|lift) ((?:both |the )?hands) to ',r'Keep \1 at ','preserve held hand height')
        if has(r'hold (?:a )?(?:deep )?backward arch',source):
            patch(r'^Arch backward with','Hold the backward arch with','preserve trunk hold')
    for s in ('left','right'):
        if p.get('path_'+s)=='starts_high_drops' and o[s]=='held_high':
            # The blind pass and local probe agree only about the starting position.
            phrase=f'Start with the screen-{s} hand near the face'
            if d.get('arms')=='one_lowers':
                phrase+=' and lower it'
                if d.get('elbow')=='rises':
                    phrase+=' as the elbow rises'
            else:
                uncertain.append('wrist endpoint')
            patch(rf'^(?:Raise|Lift) (?:the )?screen-{s} (?:arm|hand) [^,.;]*?(?:chin|head|face)(?: height)?(?: beside the head)?(?=[,.]| while |$)',
                  phrase,'high start instead of a new lift')
        path=info['arms'].get(s,{}).get('vertical')
        if o['finish']=='overlap' and path==['up'] and o[s] in ('across_up','rises'):
            patch(rf' while lowering (?:the )?screen-{s} arm (?:toward|to) (?:the )?side(?=[.])','',
                  'overlap contradicts secondary downward path')
            uncertain.append('overlapping arm identity')
    if p.get('shape')=='unclear' and o['fingers']=='unclear':
        patch(r' and fingers pointing (?:up|down)(?=[,.])','','unresolved finger direction')
    if (c.get('reach') in ('one_reaches','both_reach') and p.get('shape') in ('mixed','one_opens')
            and len(x)>1):
        patch(r'^(Start with both hands) in fists (at shoulder height)\.',
              r'\1 \2 and begin reaching forward.','separate initial pose and reach')
    if p.get('back')=='arch_in_profile' and o['facing'].startswith('edge_') and has(r'arch\w* back',source):
        patch(r'(?:then )?(?:turn|rotate) (?:the )?torso [^,.]*?back (?:turns|faces) toward the viewer',
              'arch the torso backward in profile','profile arch, not back view')
        if c.get('wrist')=='moves_down' and has(r'lower.*hand',source):
            patch(r'^(?:keep|hold) the visible arm [^,.]+,?[^.]*?(?=, arch the torso)',
                  'Lower the raised hand toward the face','restore visible hand descent')
    if (c.get('shorten')=='closer' and d.get('arms')=='one_lowers' and
            has(r'draw the knees in',source) and has('arm lowers',source)
            and has('extend.*leg.*hold.*arm',t) and has('reclined|lean.*back',o['change'])):
        patch(r'^Extend [^.]*leg[^.]*hold[^.]*arm[^.]*\.',
              'Draw the knees in toward the torso and lower the raised arm while leaning back.',
              'restore concurrent leg and arm retraction')
    if o['feet']=='hidden' and p.get('feet') in ('one','neither'):
        if p.get('feet')=='neither' or not np.isfinite(x[:,[10,13]]).all():
            patch(r'^Point the toe of the lifted screen-\w+ leg and lower it into a two-foot stance\.\s*','',
                  'unseen landing and toe')
            patch(r'^Hold (?:the |a )?two-foot stance\.\s*','','hidden stance')
            patch(r',? (?:and |while )?(?:keeping feet visible|hold both feet beneath the body|with the feet together)(?=[,.])','',
                  'unobserved feet')
            patch(r' Keep feet beneath legs\.$','','hidden feet')
            patch(r'^Keep the feet [^.]*? while holding the ', 'Hold the ','unobserved base')
        if p.get('feet')=='neither':
            uncertain.append('feet not visible')
    if d.get('arms')=='hold':
        for s in ('left','right'):
            if o[s]=='held_high':
                patch(rf'Raise (the screen-{s} hand) so (the (?:open )?umbrella [^ .]+) swings up beside ',
                      r'Keep \1 raised with the umbrella beside ','prop held, no confirmed lift')
    if c.get('others')=='yes':
        center=x[:,[2,5,8,11],0]
        loc=float(np.nanmedian(center))/704 if np.isfinite(center).any() else .5
        if ((c.get('person')=='left_third' and loc>.55) or (c.get('person')=='right_third' and loc<.45)):
            uncertain.append('pose tracks different person')
            if c.get('crossing')!='yes':
                patch(r'; shift legs into a crossed step[^.]*\.$','.','unconfirmed step across subjects')
    if p.get('push') in ('push_only','steady_in_front') and o['left']==o['right']=='held_high':
        patch(r'^Sweep (?:the )?hands downward and thrust both arms toward (screen-\w+) with open palms extended',
              r'Extend both hands toward \1 at chest height' if has('chest height',o['start']) else r'Extend both hands toward \1',
              'no preceding downward sweep')
    if 'approach without contact' in edits:
        patch(r', begin lifting', ' and begin lifting', 'preserve concurrent timing')
    if 'profile arch, not back view' in edits:
        patch(r', arch the torso', ' and arch the torso', 'preserve concurrent timing')
    if len(x)==1 and has(r'\b(?:raise|lift|turn|lower|drop|sweep|rotate)\b',t):
        uncertain.append('single frame transition')
    if t==norm(raw):
        t=raw
    return vision.sentence(t),edits,uncertain,True

def _pruned_probes(folder,frames,f,x,t,source,o,info,skipped):
    """Skip a whole request only if all its answers are unused by revise().

    Retained groups keep their exact prompts, image crops and validators. Keep
    unknown question keys by default. Recheck these gates when changing revise().
    Equivalence assumes valid answers and identical replies to retained requests.
    Skipped groups have no audit answers and cannot raise an InspectionError.
    """
    local=tasks(t,source,o,info)
    motion=detail(t,source,o)
    conflict=extra(t,source,o,info)

    def run(group,questions,unused):
        if not questions:
            return {}
        if questions.keys()<=unused:
            skipped.append(group)
            return {}
        return probe(folder,frames,f,x,questions)

    unused={'path_'+s for s in ('left','right') if o[s]!='held_high'}
    if o['fingers']!='unclear' and 'reach' not in conflict:
        unused.add('shape')
    if o['left']!='held_high' or o['right']!='held_high':
        unused.update(('state','push'))
    if not (o['facing'].startswith('edge_') and has(r'arch\w* back',norm(source))):
        unused.add('back')
    p=run('local',local,unused)

    # The motion group can affect only a wrist path, an umbrella hold or a
    # simultaneous arm/leg retraction. The other answers are audit-only here.
    unused={'legs','cross','feet'}
    lowering=any(p.get('path_'+s)=='starts_high_drops' and o[s]=='held_high'
                 for s in ('left','right'))
    if not (lowering or has('umbrella',t) or 'shorten' in conflict):
        unused.update(('arms','elbow'))
    d=run('motion',motion,unused)

    # Retain bystander and retraction checks even on mixed-topic requests.
    unused={'feet'}
    if p.get('shape') not in ('mixed','one_opens'):
        unused.add('reach')
    if p.get('back')!='arch_in_profile':
        unused.add('wrist')
    c=run('conflict',conflict,unused)
    return p,d,c


def check(folder,frames,events,xy,review,english,*,prune=False):
    result=[]
    audit=[]
    if not (len(events)==len(review)==len(english)):
        raise ValueError('Different interval counts')
    def inspect(item):
        e,r,eng=item
        a,b=vision.interval(e['f'])
        if r['f']!=e['f']:
            raise ValueError('Misaligned review and final interval')
        x=xy[a:b+1]
        marks=risks(e,r,eng,x)
        entry=dict(f=e['f'],review=r['text'],english=eng,original=e['text'],marks=marks,
                   edits=[],uncertain=[],include=True)
        if prune:
            entry['skipped_probes']=[]
        if marks:
            info=phases.evidence(xy,e['f'])
            try:
                o=observe(folder,frames,e['f'])
                if prune:
                    p,d,c=_pruned_probes(folder,frames,e['f'],x,e['text'],r['text'],o,info,
                                         entry['skipped_probes'])
                else:
                    p=probe(folder,frames,e['f'],x,tasks(e['text'],r['text'],o,info))
                    d=probe(folder,frames,e['f'],x,detail(e['text'],r['text'],o))
                    c=probe(folder,frames,e['f'],x,extra(e['text'],r['text'],o,info))
                t,edits,u,include=revise(e['text'],r['text'],eng,x,info,o,p,d,c)
                entry.update(observation=o,local=p,motion=d,conflict=c,edits=edits,uncertain=u,include=include)
                if ('english roles' in marks and subject(t)!=subject(r['text'])):
                    entry['uncertain'].append('changed limb labels')
                if 'late roles' in marks and 'body coverage' in marks and not edits:
                    entry['uncertain'].append('secondary action changed')
            except model.InspectionError:
                entry.update(uncertain=['check unavailable'])
                t=e['text']
        else:
            t=e['text']
        q=endpoints(e['text'])
        if q and entry['include'] and 'check unavailable' not in entry['uncertain']:
            try:
                z=probe(folder,frames,e['f'],x,q)
                entry['endpoint']=z
                t=end_check(t,x,z,entry['edits'],entry['uncertain'])
            except model.InspectionError:
                entry['uncertain'].append('endpoint unavailable')
        q=spatial(e['text'],r['text'])
        if q and entry['include'] and 'check unavailable' not in entry['uncertain']:
            try:
                z=probe(folder,frames,e['f'],x,q)
                entry['spatial']=z
                t=spatial_edit(t,z,entry.get('observation',{}),entry['edits'],entry['uncertain'])
            except model.InspectionError:
                entry['uncertain'].append('spatial check unavailable')
        entry['text']=t
        return entry,dict(e,text=t,include_in_caption=entry['include'],evidence_edits=entry['edits'],
                          evidence_review=entry['uncertain'])
    for entry,event in ordered(inspect, zip(events,review,english,strict=True)):
        audit.append(entry)
        result.append(event)
    model.save(folder/'evidence34.json',audit)
    return result


def text_for_caption(events):
    return ' '.join(e['text'] for e in events if e.get('include_in_caption',True))


def finish(folder,frames,obj,xy,review,english):
    events=check(folder,frames,obj['events'],xy,review,english)
    for e in events:
        e['flags']=list(e.get('flags',[]))+e['evidence_review']
    result={k:v for k,v in obj.items() if k not in ('signature','qc','caption','events')}
    result.update(events=events,caption=text_for_caption(events),pe='3.4',
                  qc=dict(flagged_intervals=sum(bool(e['flags']) for e in events)))
    model.save(folder/'final.json',result)
    return result

def endpoints(t):
    q={}
    if has(r'deepen\w* (?:the )?(?:knee|squat|lunge|pli[eé])',t):
        q['bend']='Compare BOTH knees and hip height from first to last, not absolute pose. Use one of: straighter deeper steady mixed unclear'
    if has(r'\b(?:to|at) chest (?:height|level)',t) and has(r'down|lower|drop|overhead',t):
        q['height']='What is the height of the LOWER of the two wrists at LAST frame compared to the dancer’s own shoulders? Use one of: above shoulders chest below unclear'
    if has(r'backward (?:arch|toward)|arch(?:ing)? [^.]*?backward',t):
        q['bend_axis']='Look at shoulder midpoint relative to hip center, inspect face orientation and shoulder line. Is a SIDE lean clearly visible rather than backward extension? Use one of: side_left side_right back mixed unclear'
    if has(r'from (?:the )?crossed position|across the front of (?:the )?body',t):
        q['start']='Inspect arms in FIRST frame only. Use one of: wrists_crossed together_low separated unclear'
        q['finish']='Inspect arms in LAST frame only. Use one of: wrists_crossed together_low separated unclear'
    if q:q['feet']='Are both feet clearly visible? Use one of: yes no unclear'
    return q

def releasing_knees(x):
    changes=[]
    for k in (9,12):
        u=x[:,k-1]-x[:,k]
        v=x[:,k+1]-x[:,k]
        scale=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        if not np.isfinite(scale).all() or min(scale)<900:
            return False
        angle=np.degrees(np.arccos(np.clip((u*v).sum(axis=1)/scale,-1,1)))
        changes.append(angle[-1]-angle[0])
    return min(changes)>3 and np.mean(changes)>10


def side_lean(x):
    z=x[:,[2,5,8,11]]
    valid=z[np.isfinite(z).all(axis=(1,2))]
    if len(valid)<2:
        return None
    diff=valid[:,:2].mean(axis=1)-valid[:,2:].mean(axis=1)
    if min(abs(diff[:,1]))<75:
        return None
    ratio=diff[:,0]/abs(diff[:,1])
    return 'left' if max(ratio)<-.2 else 'right' if min(ratio)>.2 else None


def end_check(t,x,z,edits,uncertain):
    if z.get('bend')=='straighter' and releasing_knees(x):
        v=re.sub(r'\bdeepen (?:the )?knee bend\b','ease out of the knee bend',t,flags=re.I)
        if v!=t:
            edits.append('bilateral knee extension')
            t=v[0].upper()+v[1:]
    if z.get('height')=='above':
        v=re.sub(r'\bdown from overhead to chest (?:height|level)', 'down from overhead toward chest height',t,flags=re.I)
        if v!=t:
            edits.append('target not yet reached')
            t=v
    if z.get('bend_axis') in ('side_left','side_right'):
        side=side_lean(x)
        if side and z['bend_axis']=='side_'+side:
            v=re.sub(r'backward arch',f'lean toward screen-{side}',t,flags=re.I)
            v=re.sub(rf'Arch the trunk (?:deeply )?backward toward screen-{side}',f'Bend the trunk toward screen-{side}',v)
            if v!=t:
                edits.append('lateral torso displacement')
                t=v
    if z.get('start')==z.get('finish')=='separated' and len(x)<=2 and has(r'sweep both arms.*across',t):
        uncertain.append('unconfirmed sweep')
    return t

def spatial(t,source):
    q={}
    if has(r'vertical',t) and has(r'leg|kick',t) and not has(r'vertical column',t):
        q['line']='At the most elevated instant compare ankle X with hip X, not knee. Is uppermost leg within ten degrees of vertical image axis? Use one of: vertical diagonal horizontal unclear'
        q['digits']='Is the SHAPE of the toes on elevated leg resolved, rather than a white motion streak? Use one of: sharp blurred unclear'
        q['action']='Do both legs move during this interval? Use one of: both one neither unclear'
    if has(r'top of (?:the )?frame',t):
        q['border']='Do hands ever enter top 10 percent of entire image? Compare to image boundary, not head. Use one of: yes no unclear'
    if has(r'cross (?:both arms|them|the arms) (?:at|across|in front of) (?:the )?chest',t):
        q['cross']='In LAST frame are the forearms visibly crossing on the chest? Ignore ribbons and sleeves blowing in the air. Use one of: yes no unclear'
        q['end']='Where are the actual forearms relative to torso in LAST frame? Use one of: image_left image_right center unclear'
    if has(r'(?:wrist|hand) (?:rises|lifts)',t) and has(r'\b(?:drop|lower)',source):
        q['visible']='Are BOTH wrist positions clearly traceable through the entire sequence? Ignore long sleeves. Use one of: yes no unclear'
    if q:q['feet']='Are both feet clearly visible? Use one of: yes no unclear'
    return q

def spatial_edit(t,z,obs,edits,uncertain):
    old=t
    if z.get('line')=='diagonal':
        t=re.sub(r'raised (?:nearly vertical|vertically)','raised diagonally',t,flags=re.I)
        t=re.sub(r'up to vertical\b','on a diagonal',t,flags=re.I)
        t=re.sub(r'from vertical\b','from a raised position',t,flags=re.I)
        t=re.sub(r' (?:high )?vertical (kick|extension)',r' diagonal \1',t,flags=re.I)
        if has(r'raised leg lowers|leg descends',obs.get('change','')):
            t=re.sub(r'^Lift the bent leg on a diagonal', 'Begin lowering the raised leg from a diagonal',t)
        if z.get('action')=='both' and has(r'^Hold .*leg',t):
            uncertain.append('leg hold disputed')
            if has('legs continue to kick',obs.get('change','')):
                t=re.sub(r'^Hold the screen-\w+ leg raised diagonally with toe pointed, keeping the other leg extended and both arms resting down at the sides\.',
                         'Continue the kicks with one leg reaching diagonally upward and the other extended lower.',t)
    if z.get('digits')=='blurred':
        t=re.sub(r' with (?:a pointed foot|(?:the )?toe pointed(?: upward)?)\b','',t,flags=re.I)
        t=re.sub(r'(?:straight )?up into a high vertical position','high',t,flags=re.I)
    if z.get('border')=='no':
        t=re.sub(r' as hands reach the top of the frame',' as the hands rise',t,flags=re.I)
        if z.get('action')=='both':
            t=re.sub(r', keeping the screen-(left|right) leg extended low as',', letting the other leg move below it as',t)
            uncertain.append('rapid leg alternation')
    if z.get('visible') in ('no','unclear') and has('hidden|obscured|concealed',obs.get('change','')):
        t=re.sub(r'^With your back oriented toward the viewer and your head tilted upward, [^.]*wrist[^.]*\.',
                 'Keep the head tilted upward.',t)
        uncertain.append('occluded arms')
    if z.get('end') in ('image_right','image_left'):
        side=z['end'].split('_')[1]
        if has(r'toward (?:the )?screen-'+('left' if side=='right' else 'right'),t):
            uncertain.append('crossing location disputed')
            if z.get('cross')=='yes' and obs.get('finish')=='overlap':
                t=re.sub(r'toward (?:the )?screen-\w+ and cross them at the chest','and bring the forearms together',t)
    if t!=old:
        edits.append('qualify spatial claims')
    return vision.sentence(t)
