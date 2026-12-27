"""Sample all even frames, then cover inclusive MotionScript intervals.
python -m experiments.dance_pe.ms42.sampling inputs.jsonl > sampling.jsonl
"""
import json,sys
def sample(events,total=81,need=3):
    picks=set(range(0,total,2))
    intervals=sorted([seg for e in events for seg in e['ranges']],key=lambda t:t[1])
    if not intervals:
        return {'frames':list(range(total)),'fallback':'no_timed_motion','unmet':[]}
    unmet=[]
    for a,b in intervals:
        if not 0<=a<=b<total:raise ValueError((a,b))
        span=set(range(a,b+1))
        while len(picks&span)<need and span-picks:
            picks.add(max(span-picks))
        if len(picks&span)<need:unmet.append([a,b])
    return dict(frames=sorted(picks),unmet=unmet)
if __name__=='__main__':
    for r in map(json.loads,open(sys.argv[1])):
        print(json.dumps(dict(case=r['case'],id=r['id'],**sample(r['events']))))
