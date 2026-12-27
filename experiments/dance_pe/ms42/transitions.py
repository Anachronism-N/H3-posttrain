"""Evidence may share two confirmation samples. Motion phases meet at one extremum."""
PAIRS = [('cross_eyes_up','cross_eyes_down'),('cross_shoulders_up','cross_shoulders_down'),
         ('leg_lift','leg_lower'),('wrists_open','wrists_close'),('ankle_gap_increases','ankle_gap_decreases'),
         ('hip_rise','hip_drop'),('lateral_out','lateral_return')]
FAMILIES={v:(i,1 if j==0 else -1)for i,p in enumerate(PAIRS) for j,v in enumerate(p)}
def phases(features):
    meta={};last={}
    for f in sorted(features,key=lambda u:(u['first'],u['last'],u['event_id'])):
        if f['status']=='review':continue
        uid=f['event_id']
        cur=meta[uid]=dict(first=f['first'],last=f['last'])
        if f['kind'] not in FAMILIES:continue
        group,sign=FAMILIES[f['kind']]
        key=(f['track'],group)
        prev=last.get(key);last[key]=f
        if prev is None:continue
        pid=prev['event_id'];prior=meta[pid]
        gap=cur['first']-prior['last']
        opposite=prev['kind']!=f['kind']
        if gap<0 and opposite:
            # Same scalar signal for each pair. Select a measured extremum, retaining every support sample.
            lo=max(prior['first']+1,cur['first']);hi=min(prior['last'],cur['last']-1)
            assert lo<=hi,(prev,f)
            assert prev['values'][lo-prev['first']:hi-prev['first']+1]==f['values'][lo-f['first']:hi-f['first']+1]
            def score(i):
                v=f['values'][i-f['first']]
                return -sign*(abs(v) if group==6 else v)
            peak=max(range(lo,hi+1),key=score)
            prior['last']=cur['first']=peak
            cur['shared_support']= -gap
            gap=0
        cur.update(previous=pid,gap=gap,link=('overlapping_evidence' if gap<0 else 'after_gap' if gap>2 else
            ('reverse' if opposite else 'continue') if not gap else 'near_reverse' if opposite else 'near_same'))
    return meta

def mark_shared_excursions(features):
    """Multiple extrema on the same extension can reuse its takeoff / return."""
    groups={}
    for f in features:
        if f['kind'] in ('lateral_out','lateral_return') and not f['flags']:
            groups.setdefault((f['track'],f['kind']),[]).append(f)
    for group in groups.values():
        accepted=[]
        for f in sorted(group,key=lambda x: (-abs(x['delta']), x['first']-x['last'], x['first'])):
            other=next((g for g in accepted if min(g['last'],f['last'])>max(g['first'],f['first'])),None)
            if other is None:
                accepted.append(f)
            else:
                f['flags'].append('shared_excursion')
                f['status']='review'
                f['same_phase_as']=other['event_id']
