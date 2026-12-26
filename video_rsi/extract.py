"""Precompute numeric probes from local pose + beat tar shards or truncated samples."""
import collections
import io
import json
import sys
import tarfile
from pathlib import Path
import numpy as np
from .timing import tracks, contrasts


def pairs(path):
    with tarfile.open(path) as tar:
        pending = {}
        try:
            for f in tar:
                name = Path(f.name)
                if not f.isfile() or name.name not in ('pose.npz','beats.json'):
                    continue
                k = name.parent.name
                d = pending.setdefault(k,{})
                d[name.name] = tar.extractfile(f).read()
                if len(d)==2:
                    pending.pop(k)
                    with np.load(io.BytesIO(d['pose.npz'])) as data:
                        b = json.loads(d['beats.json'])
                        if k != str(data['id']) or b['id'] != k:
                            raise ValueError('mismatched id')
                        yield data,b
        except tarfile.ReadError:
            if not str(path).endswith('.sample'):
                raise


def main(out, paths):
    stats = collections.Counter()
    audios, videos = set(), set()
    sets = collections.defaultdict(list)
    for path in sorted(paths):
        for data,b in pairs(path):
            stats['paired'] += 1
            a,v = b['audio_sha256'],str(data['video_sha256'])
            if not a or not v or a in audios or v in videos:
                stats['duplicate_or_missing'] += 1
                continue
            audios.add(a)
            videos.add(v)
            if str(data['split'])!='train' or not np.allclose(data['times'],np.arange(81)/16):
                stats['other_split_or_clock'] += 1
                continue
            c = tracks(data['xy'],data['score'],data['valid'])
            if c is None:
                stats['insufficient_motion'] += 1
                continue
            f = contrasts(c,b['beats'])
            if f is None:
                stats['insufficient_beats'] += 1
                continue
            split = ('test' if 'pilot' in path or 'supp' in path else
                     'cal' if '0080.' in path or '0041.' in path else 'dev')
            sets[split].append(f)
            stats[split] += 1
            stats['av_verified'] += int(b.get('audio_video_alignment_verified') is True)
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in sets.items():
        np.save(out/(name+'.npy'),np.stack(rows))
    (out/'counts.json').write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
