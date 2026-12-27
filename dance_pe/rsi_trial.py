"""Caption edit preference pilot. Selection, blinded ballots and order-swapped RGB calls."""
import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
from . import model, vision


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def dump(path,rows):
    path.write_text(''.join(model.encode(x)+'\n' for x in rows))


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def options(r,swap):
    return [r['candidate'],r['original']] if swap else [r['original'],r['candidate']]


def prepare(source,out,seed='rsi33'):
    by_id={r['id']:r for r in read(source/'captions.jsonl') if r['case']<=200}
    selected={}
    for p in sorted((source/'data').glob('*/pair*.json'),key=lambda p:digest(seed+p.parent.name+p.name)):
        uid=p.parent.name
        if uid not in by_id:
            continue
        v=by_id[uid]
        row=json.loads(p.read_text())
        f=row['f']
        fix=row['fix']
        original=next(e['text'] for e in v['events'] if e['f']==f)
        if not (row['text']==original and 1<=f[1]-f[0]<=5 and fix['decision']=='fix'
                and fix['old'] and original.count(fix['old'])==1):
            continue
        candidate=original.replace(fix['old'],fix['new']).strip()
        if not candidate or candidate==original:
            continue
        selected.setdefault(v['video_sha256'],dict(id=uid,n=v['case'],f=f,original=original,candidate=candidate,
                marks=row['marks'],sha=v['video_sha256'],pose_sha=v['pose_sha256']))
    rows=sorted(selected.values(),key=lambda r:digest(seed+r['sha']))
    for i,r in enumerate(rows):
        r.update(split='dev' if i<len(rows)*.5 else 'cal' if i<len(rows)*.7 else 'test',
                 flip=int(digest('blind'+seed+r['sha']),16)%2)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'pool.jsonl').exists() and rows!=read(out/'pool.jsonl'):
        raise ValueError('Refusing to change an existing split')
    dump(out/'pool.jsonl',rows)
    dump(out/'ballot.jsonl',[dict(n=r['n'],f=r['f'],ab=options(r,r['flip'])) for r in rows])
    print(len(rows))


PROMPT="""Compare two English dance cues against a silent RGB window sampled at 16 fps.
Only evaluate differences between A and B in frames {a} through {b} inclusive. Ignore errors they
share. Use the viewer's screen coordinates. Arm identity follows its shoulder at the first target frame,
even when wrists cross. Check start vs change vs end. Look for missed reversals, dropped simultaneous
motion, and ungrounded finger, contact or facing claims. Do not reward verbosity or generic omission.
Choose A or B only if the observable disputed fact is better in one. T for equivalent or both wrong,
U for insufficient visibility. Ignore presentation order. No outside context or inferred future motion.
Return JSON {{"fact":"short concrete visual evidence","vote":"A|B|T|U"}}.
"""


def judge(r,out,media):
    clip=media/(r['id']+'.mp4')
    if hashlib.sha256(clip.read_bytes()).hexdigest()!=r['sha']:
        raise ValueError('Video SHA mismatch')
    a,b=r['f']
    frames=vision.decode(clip)
    images=vision.view(frames,a,b,width=430)
    def validate(v):
        if v['vote'] not in ('A','B','T','U') or not isinstance(v['fact'],str):
            raise ValueError('Bad vote')
        return v
    votes=[]
    for swap in (False,True):
        q=PROMPT.format(a=a,b=b)+model.encode(dict(zip('AB',options(r,swap))))
        v=model.ask(out/r['id'],'judge'+str(a)+str(int(swap)),q,images,validate)
        vote=v['vote']
        if swap and vote in ('A','B'):
            vote={'A':'B','B':'A'}[vote]
        votes.append(dict(v,canonical=vote))
    model.save(out/r['id']/'votes.json',dict(f=r['f'],votes=votes,
            input_sha=digest(model.encode(options(r,False)))))


def run(out,media,workers):
    with cf.ThreadPoolExecutor(workers) as pool:
        for i,_ in enumerate(pool.map(lambda r:judge(r,out,media),read(out/'pool.jsonl')),1):
            if i%10==0:
                print(i,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--judge-videos',type=Path)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    prepare(a.source,a.out)
    if a.judge_videos:
        run(a.out,a.judge_videos,a.workers)
