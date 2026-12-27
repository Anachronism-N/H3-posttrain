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
from time import perf_counter
from dataclasses import asdict
from .execution import jobs, Policy, POLICY, TIMINGS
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


def run_one(row,args,entries,version,*,status=None):
    start=perf_counter()
    uid=check_uid(row['id'])
    folder=args.out/'data'/uid
    dest=folder/'final.json'
    sig=digest(encode([version,NAME,ENDPOINT,asdict(POLICY.get()),getattr(args,'lite',False),getattr(args,'lite2',False),getattr(args,'lite2_thinking',False),getattr(args,'lite21',False),row,args.translate,getattr(args,'pe32',False),getattr(args,'pe34',False)]).encode())
    if dest.exists():
        old=json.loads(dest.read_text())
        if old['signature']==sig:
            if status is not None:status['reused']=True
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
    TIMINGS.set([])
    with np.load(io.BytesIO(data),allow_pickle=False) as p:
        if str(p['id'])!=uid or p['xy'].shape!=(81,134,2) or not np.allclose(p['times'],np.arange(81)/16):
            raise ValueError('Pose layout or clock mismatch')
        is_lite=getattr(args,'lite',False)
        repair=getattr(args,'lite21',False)
        thinking=getattr(args,'lite2_thinking',False) or repair
        if getattr(args,'lite2',False) or thinking:
            from . import lite2 as lite
            is_lite=True
        elif is_lite:
            from . import lite
        notes=(lite.observe if is_lite else observe)(frames,folder)
        save(folder/'watch.json',notes)
        phase='translate' if args.translate else 'check'
        if getattr(args,'pe34',False):
            phase+='34'
        elif getattr(args,'pe32',False):
            phase+='32'
        if thinking:
            result=lite.generate(row,p,folder,frames,notes,args.translate and not repair,think=True)
            if repair:
                from . import lite21,motion
                result=lite21.refine(result,frames,folder,args.translate,xy=motion.analyze(p)[1])
        elif is_lite:
            result=lite.generate(row,p,folder,frames,notes,args.translate)
        else:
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
    save(folder/'timing.json',dict(elapsed_s=round(perf_counter()-start,6),
                                   calls=TIMINGS.get(),policy=asdict(POLICY.get())))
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
    p.add_argument('--request-workers',type=int,default=0,
                   help='Global in-flight HTTP limit per process, enable ordered intra-clip concurrency above 1. Zero retains serial stages per clip.')
    p.add_argument('--prune-inactive',action='store_true',help='Skip PE 3.4 probe groups unused by the current decision rules. Fewer audit answers.')
    p.add_argument('--no-think-local34',action='store_true',help='Experimental: direct answers only for local34 categorical probes.')
    p.add_argument('--no-think-grammar',action='store_true',help='Experimental: direct answers only for language32.')
    p.add_argument('--ids',nargs='+')
    p.add_argument('--limit',type=int)
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    version_options=p.add_mutually_exclusive_group()
    version_options.add_argument('--lite21',action='store_true',help='Lite 2 thinking, with frame-local proposal and independent visual adjudication')
    version_options.add_argument('--lite2-thinking',action='store_true',help='Same Lite 2 with thinking in the six fusion calls only')
    version_options.add_argument('--lite2',action='store_true',help='Six windows, independent upper and lower readings, non-thinking fusion, locked action words')
    version_options.add_argument('--lite',action='store_true',help='PE-Lite, 3 observations, 3 fusions, 0 to 3 checks and 1 grammar edit')
    version_options.add_argument('--pe34',action='store_true',help='PE 3.2 with interval evidence checks before export')
    version_options.add_argument('--pe32',action='store_true',help='Use guarded evidence, grammar-only flow and constrained motion edits')
    p.add_argument('--translate',action='store_true')
    args=p.parse_args()
    policy=Policy(args.prune_inactive,args.no_think_local34,args.no_think_grammar)
    if policy!=Policy() and not args.pe34:
        p.error('Use --pe34 with probe pruning or thinking ablations')
    if args.request_workers<0:
        p.error('--request-workers must be non-negative')
    if ENDPOINT.startswith('https://dashscope.aliyuncs.com/') and not os.getenv('DASHSCOPE_API_KEY') and os.getenv('PE_OFFLINE')!='1':
        p.error('Configure a private PE_BASE_URL, DASHSCOPE_API_KEY or PE_OFFLINE=1')
    if not 0<=args.rank<args.shards or args.workers<1 or not (args.videos or args.video_tars):
        p.error('Invalid shard, worker count or media source')
    entries=index(args.video_tars)
    version=digest(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py'))))
    args.out.mkdir(parents=True,exist_ok=True)
    name=f'{args.rank:04}-of-{args.shards:04}'
    # Subset checks must never replace an existing full shard in the run directory.
    if args.lite21 and (args.ids or args.limit):
        name+='-subset-'+digest(encode([args.ids,args.limit]).encode())[:10]
    done=failed=reused=0
    completed=[]
    run_start=perf_counter()
    def job(row):
        try:
            if not args.videos and row['id'] not in entries:
                raise FileNotFoundError('No video in supplied archives')
            status={}
            return True,execute(run_one,row,args,entries,version,status=status),status.get('reused',False)
        except Exception as exc:
            return False,dict(id=row['id'],error=type(exc).__name__,reason=str(exc)[:300]),False
    output=args.out/f'captions-{name}.jsonl'
    tmp=output.with_suffix(f'.{os.getpid()}.partial' if args.lite21 else '.partial')
    with jobs(args.request_workers,policy) as execute, cf.ThreadPoolExecutor(args.workers) as pool, tmp.open('w') as ok, (args.out/f'failures-{name}.jsonl').open('w') as bad:
        # Keep bounded memory even under Python versions whose map is eager.
        import itertools
        rows=selected(args)
        while chunk:=list(itertools.islice(rows,args.workers*3)):
            for success,obj,reused_clip in pool.map(job,chunk):
                if success:completed.append(obj['id'])
                reused+=int(reused_clip)
                print(encode(obj),file=ok if success else bad,flush=True)
                done+=int(success)
                failed+=int(not success)
                print(name,obj['id'],done,failed,flush=True)
    if done+failed==0:
        raise SystemExit('No rows in shard')
    if args.lite21 and failed:
        os.replace(tmp,output.with_suffix('.incomplete'))
        raise SystemExit(f'{failed} failed, no complete shard published. Resume with the same arguments.')
    os.replace(tmp,output)
    save(args.out/f'speed-{name}.json',dict(elapsed_s=round(perf_counter()-run_start,6),
        done=done,failed=failed,workers=args.workers,request_workers=args.request_workers,
        ids=completed,reused=reused,policy=asdict(policy)))
    if failed:
        raise SystemExit(f'{failed} failed, rerun with the same command to resume')


if __name__=='__main__':
    main()
