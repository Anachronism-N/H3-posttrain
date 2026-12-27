"""Read-back checks for channel coverage, support values and event timing."""
import re

def bits(a,b):
    assert 0<=a<b<=80
    return (1<<b)-(1<<a)
def verify(row):
    source=row['events'];meta=row['source_meta']
    expected={};prev={};tracks={};obs=0
    assert len(meta)==len(source)
    for i,e in enumerate(source):
        uid=e['event_id'];s=e['support'];a=s['frame_indices'][0];b=s['frame_indices'][-1]
        assert uid==f'e{i:04d}' and s['frame_indices']==list(range(a,b+1))
        assert b-a+1==len(s['values'])==len(s['times'])==len(s['dt_seconds'])+1
        assert e['start']==a/16 and e['end']==b/16 and s['values'][-1]-s['values'][0]==s['delta']
        assert s['delta']/(e['end']-e['start'])==s['mean_speed_per_s']
        m=meta[uid];assert m.get('previous')==prev.get(s['signal'])
        if 'previous'in m:
            assert meta[m['previous']]['last']+m['gap']==a
            assert meta[m['previous']]['track']==m['track']
        assert m['first']==a and m['last']==b
        prev[s['signal']]=uid;expected[uid]=bits(a,b);tracks[uid]=m['track']
    for j,e in enumerate(row['extra']):
        uid=e['event_id'];a=e['first'];b=e['last']
        assert uid==f'x{j:04d}'and len(e['values'])==b-a+1 and e['delta']==e['values'][-1]-e['values'][0]
        assert all(u in meta and meta[u]['track']==e['track']for u in e.get('anchors',[]))
        assert bool(e['flags'])==(e['status']=='review')
        if not e['flags']:
            m=row['extra_meta'][uid]
            assert a<=m['first']<m['last']<=b
            if 'previous' in m:
                prev_m=row['extra_meta'][m['previous']]
                assert m['first']-prev_m['last']==m['gap']
                assert m['gap']>=0
            expected[uid]=bits(m['first'],m['last']);tracks[uid]=e['track'];obs+=1
    spans={};end=0;parallel=False
    for a,b,ids in row['active_intervals']:
        assert a>=end and len(ids)==len(set(ids))
        end=b;parallel|=len(ids)>1;v=bits(a,b)
        for u in ids:spans[u]=spans.get(u,0)|v
    assert expected==spans
    assert {uid:track for track,ids in row['tracks'].items()for uid in ids}==tracks
    ids=re.findall(r'^\[\d+-\d+ ([ex]\d+)',row['ms_text'],re.M)
    assert len(ids)==len(expected) and set(ids)==expected.keys()
    return obs,parallel
