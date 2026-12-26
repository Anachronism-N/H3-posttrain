"""Shard streaming MS4.2 → English timed choreography with per-clip recovery."""
import argparse
import concurrent.futures as cf
import gzip
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import numpy as np
from . import pipeline
from .model import encode, save, NAME, ENDPOINT, RECEIPTS
from .vision import decode,observe


def digest(b):
    return hashlib.sha256(b).hexdigest()


def source_rows(paths):
    for path in paths:
        if path.is_dir():
            yield from source_rows(sorted(path.glob('pose_*.jsonl.gz')))
        elif path.suffix=='.json':
            yield json.loads(path.read_text())
        else:
            with (gzip.open if path.suffix=='.gz' else open)(path,'rt',encoding='utf8') as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)


def index(paths):
    # Seekable uncompressed tar. Do not unpack or trust member filenames.
    entries={}
    for archive in paths:
        with tarfile.open(archive,'r:') as t:
            for m in t:
                if not m.isfile() or not m.name.endswith('.mp4'):
                    continue
                uid=Path(m.name).stem
                if uid in entries:
                    raise ValueError('Ambiguous video '+uid)
                entries[uid]=(archive,m.offset_data,m.size)
    return entries


def payload(path,offset,n):
    if not 0<n<=256*1024**2:
        raise ValueError('Invalid media member size')
    with path.open('rb') as f:
        f.seek(offset)
        return f.read(n)


@lru_cache(maxsize=4)
def pose_index(archive):
    positions={}
    with tarfile.open(archive,'r:') as tar:
        for m in tar:
            path=Path(m.name)
            if not m.isfile() or path.name!='pose.npz':
                continue
            uid=path.parent.name
            if uid in positions:
                raise ValueError('Duplicate pose '+uid)
            positions[uid]=(archive,m.offset_data,m.size)
    return positions


def pose_bytes(root,row):
    uid=row['id']
    p=root/(uid+'.npz')
    if p.is_file():
        return p.read_bytes()
    archive=root/Path(row['pose_archive']).name
    return payload(*pose_index(archive)[uid])


def check_uid(uid):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',uid):
        raise ValueError('Unsafe id')
    return uid


def run_one(row,args,entries,version):
    uid=check_uid(row['id'])
    folder=args.out/'data'/uid
    dest=folder/'final.json'
    sig=digest(encode([version,NAME,ENDPOINT,row,args.translate,getattr(args,'pe32',False),getattr(args,'pe34',False)]).encode())
    if dest.exists():
        old=json.loads(dest.read_text())
        if old['signature']==sig:
            return old
    data=pose_bytes(args.poses,row)
    vid=payload(*entries[uid]) if uid in entries else (args.videos/(uid+'.mp4')).read_bytes()
    if digest(data)!=row['pose_sha256'] or digest(vid)!=row['video_sha256']:
        raise ValueError('Video/pose hash mismatch')
    if row['fps']!=16 or row['frame_count']!=81:
        raise ValueError('Unsupported clip clock')
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'dance.mp4'
        file.write_bytes(vid)
        frames=decode(file)
    RECEIPTS.set([])
    with np.load(io.BytesIO(data),allow_pickle=False) as p:
        if str(p['id'])!=uid or p['xy'].shape!=(81,134,2) or not np.allclose(p['times'],np.arange(81)/16):
            raise ValueError('Pose layout or clock mismatch')
        notes=observe(frames,folder)
        save(folder/'watch.json',notes)
        phase='translate' if args.translate else 'check'
        if getattr(args,'pe34',False):
            phase+='34'
        elif getattr(args,'pe32',False):
            phase+='32'
        result=pipeline.generate(row,p,folder,frames,notes,phase)
    run=[]
    for name in RECEIPTS.get():
        path=folder/'calls'/name
        if not path.is_file():
            run.append(dict(path=path.with_suffix('.blocked').name,status='blocked'))
            continue
        receipt=json.loads(path.read_text())
        run.append(dict(path=name,status=receipt.get('finish'),usage=receipt.get('usage')))
    save(folder/'receipts.json',run)
    result['signature']=sig
    result['pose_archive']=Path(row['pose_archive']).name
    result['motion_event_count']=len(row['events'])+len(row['extra'])
    result['qc']={'flagged_intervals':sum(bool(e['flags']) for e in result['events']),
                  'untimed_input':not bool(result['motion_event_count'])}
    save(dest,result)
    return result


def selected(args):
    seen=set()
    for row in source_rows(args.ms):
        uid=check_uid(row['id'])
        if args.ids and uid not in args.ids:
            continue
        if int(digest(uid.encode())[:12],16)%args.shards!=args.rank:
            continue
        if uid in seen:
            raise ValueError('Duplicate id '+uid)
        seen.add(uid)
        yield row
        if args.limit and len(seen)>=args.limit:
            break


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--ms',type=Path,nargs='+',required=True)
    p.add_argument('--videos',type=Path)
    p.add_argument('--video-tars',nargs='+',type=Path,default=[])
    p.add_argument('--poses',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--ids',nargs='+')
    p.add_argument('--limit',type=int)
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    version_options=p.add_mutually_exclusive_group()
    version_options.add_argument('--pe34',action='store_true',help='PE 3.2 with interval evidence checks before export')
    version_options.add_argument('--pe32',action='store_true',help='Use guarded evidence, grammar-only flow and constrained motion edits')
    p.add_argument('--translate',action='store_true')
    args=p.parse_args()
    if ENDPOINT.startswith('https://dashscope.aliyuncs.com/') and not os.getenv('DASHSCOPE_API_KEY') and os.getenv('PE_OFFLINE')!='1':
        p.error('Configure a private PE_BASE_URL, DASHSCOPE_API_KEY or PE_OFFLINE=1')
    if not 0<=args.rank<args.shards or args.workers<1 or not (args.videos or args.video_tars):
        p.error('Invalid shard, worker count or media source')
    entries=index(args.video_tars)
    version=digest(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py'))))
    args.out.mkdir(parents=True,exist_ok=True)
    name=f'{args.rank:04}-of-{args.shards:04}'
    done=failed=0
    def job(row):
        try:
            if not args.videos and row['id'] not in entries:
                raise FileNotFoundError('No video in supplied archives')
            return True,run_one(row,args,entries,version)
        except Exception as exc:
            return False,dict(id=row['id'],error=type(exc).__name__,reason=str(exc)[:300])
    output=args.out/f'captions-{name}.jsonl'
    tmp=output.with_suffix('.partial')
    with cf.ThreadPoolExecutor(args.workers) as pool, tmp.open('w') as ok, (args.out/f'failures-{name}.jsonl').open('w') as bad:
        # Keep bounded memory even under Python versions whose map is eager.
        import itertools
        rows=selected(args)
        while chunk:=list(itertools.islice(rows,args.workers*3)):
            for success,obj in pool.map(job,chunk):
                print(encode(obj),file=ok if success else bad,flush=True)
                done+=int(success)
                failed+=int(not success)
                print(name,obj['id'],done,failed,flush=True)
    if done+failed==0:
        raise SystemExit('No rows in shard')
    os.replace(tmp,output)
    if failed:
        raise SystemExit(f'{failed} failed, rerun with the same command to resume')


if __name__=='__main__':
    main()
