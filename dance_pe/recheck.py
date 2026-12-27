"""Replay only the terminal checks on immutable PE3 outputs and PE2 source observations."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import batch, grounding, model, motion, vision


def replay(source, baseline, out, videos, poses, uid, decoder=vision.decode):
    uid=batch.check_uid(uid)
    if out.resolve() in (source.resolve(),baseline.resolve()):
        raise ValueError('Choose a distinct output directory')
    folder=out/'data'/uid

    def read(root,name):
        return json.loads((root/'data'/uid/(name+'.json')).read_text())

    result=read(baseline,'final')
    raw=read(source,'final')
    if result['id']!=uid or result['model']!=model.NAME or result['fps']!=16:
        raise ValueError('Unexpected model, ID or clock')
    if not raw.get('signature') or raw['signature']!=result.get('source_signature'):
        raise ValueError('Baseline without matching source')
    if any(result[k]!=raw[k] for k in ('id','model','fps','pose_sha256','video_sha256')):
        raise ValueError('Mismatched inputs')
    v=videos/(uid+'.mp4')
    p=poses/(uid+'.npz')
    for path,field in [(v,'video_sha256'),(p,'pose_sha256')]:
        if batch.digest(path.read_bytes())!=result[field]:
            raise ValueError('Source digest mismatch')
    with np.load(p,allow_pickle=False) as pose:
        if str(pose['id'])!=uid or not np.allclose(pose['times'],np.arange(81)/16):
            raise ValueError('Pose clock or ID mismatch')
        _,xy=motion.analyze(pose)
    model.RECEIPTS.set([])
    class Lazy:
        frames=None
        def __getitem__(self,index):
            if self.frames is None:
                self.frames=decoder(v)
            return self.frames[index]
    old=result['events']
    events=grounding.check(folder,Lazy(),xy,old,read(source,'review'),read(source,'english'))
    for e in events:
        if e.get('needs_review'):
            e['flags']=list(dict.fromkeys(e['flags']+['grounding review']))
    result.update(stage='verified_actions',events=events,caption=' '.join(e['text'] for e in events),
                  previous_qc=result.get('qc'),qc=dict(
                      flagged_intervals=sum(bool(e['flags']) for e in events),
                      targeted=sum(bool(e.get('needs_review')) for e in events),
                      modified=sum(e['text']!=o['text'] for e,o in zip(events,old,strict=True))))
    model.save(folder/'requests.json',model.RECEIPTS.get())
    model.save(folder/'final.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('source','baseline','out','videos','poses'):
        parser.add_argument('--'+k,required=True,type=Path)
    args=parser.parse_args()
    rows=[]
    for path in sorted((args.baseline/'data').glob('*/final.json')):
        rows.append(model.encode(replay(**vars(args),uid=path.parent.name)))
    if not rows:
        raise ValueError('Empty baseline')
    (args.out/'captions.jsonl').write_text('\n'.join(rows)+'\n')


if __name__=='__main__':
    main()
