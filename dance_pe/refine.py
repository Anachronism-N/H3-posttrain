"""Replay the final fidelity pass on an existing PE batch without changing its files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
from . import batch, fidelity, editor, motion, vision
from .model import NAME, RECEIPTS, encode, save
from .limits import foot_review_flags


def refine(src,dest,videos,poses,uid,translate=False,decoder=vision.decode):
    uid=batch.check_uid(uid)
    old=src/'data'/uid
    folder=dest/'data'/uid
    if folder.resolve()==old.resolve():
        raise ValueError('Refine into a separate output directory')

    def load(k):
        return json.loads((old/(k+'.json')).read_text())

    origin=load('final')
    if origin['id']!=uid or origin['fps']!=16 or origin['model']!=NAME:
        raise ValueError('Source model, clock or ID mismatch')
    v=videos/(uid+'.mp4')
    p=poses/(uid+'.npz')
    for f,k in [(v,'video_sha256'),(p,'pose_sha256')]:
        if batch.digest(f.read_bytes())!=origin[k]:
            raise ValueError('Source digest mismatch')
    with np.load(p,allow_pickle=False) as pose:
        if str(pose['id'])!=uid or not np.allclose(pose['times'],np.arange(81)/16):
            raise ValueError('Pose clock or ID mismatch')
        _,xy=motion.analyze(pose)
    RECEIPTS.set([])
    raw,review,pre,limited=[load(k) for k in ('english','review','prelimit','limited')]
    clean=fidelity.prepare(folder,limited,raw,review,pre)
    save(folder/'base.json',clean)
    frames=decoder(v)
    clean=fidelity.verify(folder,frames,xy,clean,review)
    save(folder/'v3.json',clean)
    clean=fidelity.finish_checks(folder,clean,raw,review,xy)
    clean=fidelity.motion_checks(folder,frames,xy,clean)
    from .grounding import check
    clean=check(folder,frames,xy,clean,review,raw)
    notes=load('watch')
    changes=[]
    for event,previous in zip(clean,origin['events'],strict=True):
        if event['f']!=previous['f']:raise ValueError('Retiming')
        for key in ('motion','blind','crops','checks'):
            event[key]=previous[key]
        flags=editor.flags(event['text'])+foot_review_flags(event,notes)
        flags.extend(x for x in previous['flags'] if 'unavailable' in x)
        if event.get('unresolved'):flags.append('manual review')
        if event.get('audit_missing'):flags.append('visual correction unverified')
        if event.get('needs_review'):flags.append('grounding review')
        event['flags']=flags
        if event['text']!=previous['text']:
            changes.append(dict(f=event['f'],old=previous['text'],new=event['text']))
        if event.get('reason')=='residual uncertainty':
            event['previous_reason']=event.pop('reason')
    if translate:
        save(folder/'zh.json',editor.translate(folder,clean))
    result={k:origin[k] for k in ('id','fps','model','split','video_sha256','pose_sha256',
                                  'motion_event_count','pose_archive')}
    result.update(events=clean,caption=' '.join(e['text'] for e in clean),
                  source_signature=origin.get('signature'),stage='fidelity',
                  qc=dict(flagged_intervals=sum(bool(e['flags']) for e in clean),modified=len(changes)))
    save(folder/'changes.json',changes)
    save(folder/'requests.json',RECEIPTS.get())
    save(folder/'final.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['src','out','videos','poses']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--translate',action='store_true')
    args=p.parse_args()
    ids=sorted(path.parent.name for path in (args.src/'data').glob('*/final.json'))
    if not ids:raise ValueError('No source records')

    def job(uid):
        return refine(args.src,args.out,args.videos,args.poses,uid,args.translate)
    with ThreadPoolExecutor(args.workers) as pool:
        lines=[encode(x) for x in pool.map(job,ids)]
    (args.out/'captions.jsonl').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
