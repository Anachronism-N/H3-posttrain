"""Replay PE3.2 final checks on saved PE3.1 results without RGB or model requests."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from . import model, motion, safe_edit


def restore(obj,xy,raw):
    def load(name):
        return json.loads((raw/(name+'.json')).read_text())
    events,log=safe_edit.check(obj['events'],xy,load('review'),load('english'),
                               load('polished'),load('flow'),load('stills'))
    if [i for e in events for i in range(e['f'][0],e['f'][1]+1)]!=list(range(81)):
        raise ValueError('Invalid time partition')
    for e in events:
        if 'phase_risks' in e:
            e['flags']=list(dict.fromkeys([*e.get('flags',[]),'phase review']))
    result=dict(obj,events=events,caption=' '.join(e['text'] for e in events),variant='pe32-replay')
    if 'signature' in result:
        result['source_signature']=result.pop('signature')
    result['qc']=dict(obj.get('qc',{}),flagged_intervals=sum(bool(e.get('flags')) for e in events))
    return result,log


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['captions','raw','poses','out']:
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with args.captions.open() as src,(args.out/'captions.jsonl').open('x') as writer:
        for line in src:
            obj=json.loads(line)
            uid=obj['id']
            if not uid.isalnum() or obj['fps']!=16:
                raise ValueError('Invalid id or fps')
            pose=args.poses/(uid+'.npz')
            if hashlib.sha256(pose.read_bytes()).hexdigest()!=obj['pose_sha256']:
                raise ValueError('Pose mismatch '+uid)
            with np.load(pose,allow_pickle=False) as data:
                if str(data['id'])!=uid or not np.allclose(data['times'],np.arange(81)/16):
                    raise ValueError('Pose timeline mismatch '+uid)
                xy=motion.analyze(data)[1]
            result,log=restore(obj,xy,args.raw/uid)
            model.save(args.out/'data'/uid/'phases.json',log)
            writer.write(model.encode(result)+'\n')


if __name__=='__main__':
    main()
