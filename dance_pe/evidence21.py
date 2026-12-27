"""Apply the independent pass only to its measured property. No clip or reference IDs."""
import re
from difflib import SequenceMatcher
from . import contact21

SIDE = re.compile(r'screen-(?:left|right)',re.I)
PARTS = re.compile(r"\b(?:feet|foot|ankle|legs?|knees?|toes?|heel|thighs?)\b",re.I)
NO_TEXT = re.compile(r'\b(?:obscured|occluded|hidden|unseen|uncertain|blurred|unclear|seems|appears|possibly|guess|frame|visible|image|couch)\b|[0-9]',re.I)
SIGN = re.compile(r'\b(heart|diamond|triangle|circle|star|oval)\b',re.I)
CONTACT = re.compile(r'\b(?:cross(?:es|ing|ed)?|clasp\w*|join\w*|touch\w*|meet\w*|grip\w*|grasp\w*|heart|clap\w*|grab\w*|lock\w*|interlock\w*)\b',re.I)
STRONG_X = re.compile(r'\b(?:form(?:s|ed|ing)? (?:a |an )?(?:clear |visible )?X|(?:forearms|wrists|arms) (?:clearly |visibly |are |remain )*cross(?:ed|ing)?|(?:an? |clear )X (?:is )?(?:visible|formed)|order (?:reverses|swaps))\b',re.I)
PHRASE = re.compile(r'\b(cross|crossing) ((?:the |both )?hands|them)(?: together)?\b',re.I)


def cited(reason,a,b):
    return any(a<=int(v)<=b for v in re.findall(r'(?<!\d)\d{1,2}(?!\d)',reason))


def protective(t,p):
    old,new=p['old'],p['new']
    l=t.index(old)
    if l and t[l-1]=='-' or t[l+len(old):].startswith('-'):
        return 'Split hyphenated word'
    if re.search(r'screen-screen-|\b(?:seems|without|perhaps|unseen|occluded)\b',new,re.I):
        return 'Unfit replacement'
    object_names=lambda text:set(re.findall(r'\b(?:toy|tassel|doll|sleeve|sash|skirt|dress|scarf|bottle|ribbon|ball|flower|pole|wand|fan)\b',text.lower()))
    if object_names(new)-object_names(old):
        return 'New object or wardrobe substituted for motion'
    if p.get('source')=='paired':
        if not cited(p['decision'],p['first'],p['last']):
            return 'No in-range visual citation'
        if SIDE.findall(old)!=SIDE.findall(new) and re.search(r'\b(?:unclear|uncertain|cannot|occluded|impossible)\b',p['decision'],re.I):
            return 'Uncertain side evidence'
        if re.search(r'\b(?:mouth|smile|teeth)\b',old,re.I) and not re.search(r'hand|finger',old,re.I):
            return 'Expression only'
        if re.search(r'\b(?:balance|weight|support)\b',old,re.I) and SIDE.findall(old)!=SIDE.findall(new):
            if not re.search(r'\b(?:planted|support\w*|weight\w*|bearing|standing|floor|ground)\b',p['decision'],re.I):
                return 'Support foot not established'
    return ''


def local_claims(t,e):
    # Neutralize a specific clasp, leaving the hand height and all concurrent actions.
    if 'hands' not in e['fields']:
        return
    facts=e['facts']
    if not facts.strip():
        return
    m=re.search(r'\bclasped (?:behind|at|above|in front of) (?:the )?((?:lower |upper )?(?:head|neck|back|chest|waist|face))\b',t,re.I)
    if m and not re.search(r'\b(?:clasped|interlocked|locked together)\b',facts,re.I):
        yield m[0],'held near the '+m[1],'contact'
    # Shape names require more than resemblance. Keep the independently visible location.
    sign=SIGN.search(t)
    if sign and not re.search(r'\b'+sign[1]+r'\b(?![- ]like)',facts,re.I):
        m=re.search(r'\bto form (?:a|an) '+sign[1]+r'(?: shape)?(?: and hold it)?',t,re.I)
        if m and 'fingertip' in facts.lower():
            yield m[0],'with fingertips close','contact'
        m=re.search(r'\bfrom the '+sign[1]+r'(?: shape)?\b',t,re.I)
        if m and 'chest' in facts.lower():
            yield m[0],'at chest level','contact'
    # Avoid claiming wrist exchange from an image-plane sweep toward midline.
    m=PHRASE.search(t)
    positive=re.sub(r'\b(?:no|not|never|without|neither)\b[^.;,]*','',facts,flags=re.I)
    if not m or STRONG_X.search(positive) or not re.search(r'wrists?|hands?',facts,re.I):
        return
    if m[2].lower()=='them' and not re.search(r'\bhands\b',t[:m.start()],re.I):
        return
    if not re.search(r'\b(?:higher|separate|close|blur\w*|no X|no clear X|no crossing)\b',facts,re.I):
        return
    verb='moving' if m[1].lower()=='crossing' else 'move'
    if m[1][0].isupper():
        verb=verb.capitalize()
    new=verb+' '+m[2]
    if re.search(r'\bhigher\b',positive,re.I) and re.search(r'\blower\b',positive,re.I):
        new+=' at different heights'
    yield m[0],new,'cross'


def focused(rows,measure,proposed,reject,labels):
    """Prefer conservative weakening over a second, unsupported replacement contact."""
    facts={e['first']:e for e in measure if e['facts'].strip()}
    out=[]
    for a,e in facts.items():
        b,t=rows[a]
        for old,new,kind in local_claims(t,e):
            if t.count(old)==1:
                out.append(dict(first=a,last=b,old=old,new=new,kind=kind,source='predicate',
                                why='Require positive evidence for this attribute',decision=e['facts'],accepted=True))
    for p in proposed:
        a=p['first']
        if a not in facts:
            continue
        e=facts[a]
        b,t=rows[a]
        old,new=p['old'],p['new']
        reason=reject(t,old,new)
        if reason=='Excessive loss of context' and len(old.split())<=len(t.split())*.48 and len(new.split())<len(old.split()):
            # Shortening an unsupported predicate may be sufficient. Re-run the
            # other lexical checks with the span ratio disabled.
            reason=reject(t,old,new,short_ok=True)
        fields=set(e['fields'])
        if p['kind']=='turn':
            if 'torso' not in fields or not re.search(r'\b(?:torso|chest|rotation|body|rotate|turn|spin)\b',old,re.I):
                reason='Outside measured torso'
        elif p['kind'] in ('contact','cross','object'):
            if not fields.intersection({'hands','object'}) or not (CONTACT.search(old) or contact21.PROP.search(old)):
                reason='Outside measured predicate'
        else:
            reason='Outside focused scope'
        if PARTS.search(new) or NO_TEXT.search(new) or labels(new)-labels(old):
            reason='Unsupported addition'
        if SIDE.findall(new)!=SIDE.findall(old):
            if p['kind']!='turn' or not SIDE.findall(new) or not all(s.lower() in e['facts'].lower() for s in SIDE.findall(new)):
                reason='Side substitution outside measured turn'
        if not p['why'].strip():
            reason='Missing evidence'
        p.update(source='measurement',accepted=not reason,decision=reason or e['facts'])
        out.append(p)
    return out


def combine(rows,focus,paired):
    """Apply disjoint edits once in coordinates of the immutable v2 sentence."""
    all_edits=focus+paired
    texts={}
    for a,(b,t) in rows.items():
        changes=[]
        for p in all_edits:
            if p['first']!=a or not p['accepted']:
                continue
            old=p['old']
            start=t.index(old)
            end=start+len(old)
            reason=protective(t,p)
            if any(l<end and r>start for l,r,_ in changes):
                reason='Overlapping change'
            if reason:
                p.update(accepted=False,decision=reason)
                continue
            changes.append((start,end,p))
        s=t
        for l,r,p in sorted(changes,reverse=True):
            s=s[:l]+p['new']+s[r:]
        keep=sum(x.size for x in SequenceMatcher(None,t.lower().split(),s.lower().split(),autojunk=False).get_matching_blocks())
        if (len(s.split())<.70*len(t.split()) or keep<.42*len(t.split()) or
            re.search(r'\b(screen-left|screen-right)\s+\1\b|screen-screen-',s)):
            for _,_,p in changes:
                p.update(accepted=False,decision='Combined edit would change too much of this cue')
            s=t
        texts[a]=s
    return texts,all_edits


def check_step_side(p,xy):
    """Do not change a stepping/support side from the distal foot's position.
    Pose is only a veto, not a way of selecting a replacement side.
    """
    import numpy as np
    if not p['accepted'] or SIDE.findall(p['old'])==SIDE.findall(p['new']):
        return ''
    pair=p['old']+' '+p['new']
    if not re.search(r'screen-(left|right) (foot|knee|heel|ankle|leg)\b',pair,re.I):
        return ''
    if not re.search(r'\b(foot|knee|heel|ankle|step\w*|stand\w*|support\w*|balanc\w*|weight|plant\w*|cross\w*|land\w*)\b',pair,re.I):
        return ''
    if xy is None:
        return 'No step-side track'
    region=xy[max(0,p['first']-2):p['last']+2,8:14,:]
    if not np.isfinite(region).all():
        return 'Incomplete hip/knee/ankle chains'
    gap=region[:,:3,0]-region[:,3:,0]
    if (np.sign(gap[0,0])*gap<12).any() or np.min(np.abs(gap[:,0]))<40:
        return 'Lower limbs overlap or exchange sides'
    if np.max(np.linalg.norm(np.diff(region,axis=0),axis=2))>180:
        return 'Discontinuous lower-limb tracks'
    if np.ptp(region[:,[2,5]],axis=0).max()<8:
        return 'Foot tracks do not show a step'
    return ''


def isolate_attributes(p,text,observations):
    """A bundled leg edit cannot flip head direction. A single static reading
    cannot remove a transition. Do not flip profiles in an occluded torso view.
    """
    if not p['accepted']:
        return ''
    old,new=p['old'],p['new']
    if p['source']=='measurement' and p['kind']=='turn':
        if re.search(r'\b(?:rotat\w*|turn\w*|spin\w*)\b',old,re.I) and not re.search(r'\b(?:rotat\w*|turn\w*|spin\w*)\b',new,re.I):
            return 'Single observation cannot remove a dynamic body turn'
    if p['source']!='paired':
        return ''
    if SIDE.findall(old)!=SIDE.findall(new) and re.search(r'\bprofile\b',old,re.I):
        facts=' '.join(o['facts'] for o in observations if o['first']==p['first'] and 'torso' in o['fields'])
        if re.search(r'\b(?:hidden|occluded|blocked|obscured|unclear|covered)\b',facts,re.I):
            return 'Occluded torso cannot authorize a profile reversal'
    parts=[s.rsplit(' and ',1)for s in (old,new)]
    if all(len(v)==2 and PARTS.search(v[0]) and re.match(r'(?:the )?(?:face|head|chin)\b',v[1],re.I) for v in parts):
        if SIDE.findall(parts[0][1])!=SIDE.findall(parts[1][1]):
            if text.count(parts[0][0])!=1 or not parts[1][0]:
                return 'Cannot separate unrelated changes'
            p.update(original_old=old,original_new=new,old=parts[0][0],new=parts[1][0],partial=True)
    return ''
