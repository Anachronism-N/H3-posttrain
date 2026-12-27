"""Optional. Verify original MotionScript manifests against probe.py's NPZ hashes."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tarfile


def require(ok, description):
    if not ok:
        raise ValueError(description)


def audit(windows, source_manifest, packs):
    rows = {}
    with Path(windows).open(encoding='utf8') as f:
        for line in f:
            x = json.loads(line)
            require(x['id'] not in rows,'duplicate ID')
            rows[x['id']] = x
    needed = defaultdict(list)
    with Path(source_manifest).open(encoding='utf8') as f:
        for line in f:
            entry = json.loads(line)
            if entry['id'] in rows:
                needed[entry['original_metadata_archive_sha256']].append(entry)
    seen = set()
    counts = Counter()
    types = Counter()
    for key, entries in needed.items():
        path = Path(packs) / (key+'.tar')
        require(hashlib.sha256(path.read_bytes()).hexdigest()==key,'pack hash mismatch')
        with tarfile.open(path,'r:') as archive:
            for item in entries:
                sid = item['id']
                target = rows[sid]
                require(sid not in seen,'ambiguous original for '+sid)
                data = archive.extractfile(item['original_metadata_member']).read()
                require(hashlib.sha256(data).hexdigest()==item['original_metadata_sha256'],'member hash mismatch')
                source = json.loads(data)
                manifest, draft = source['manifest'], source['draft']
                require(manifest['id']==draft['id']==sid and manifest['split']==target['split']
                        and manifest['video_sha256']==target['video_sha256']
                        and manifest['npz_sha256']==target['npz_sha256']
                        and (manifest['width'],manifest['height'])==(704,1280)
                        and manifest['joint_layout']['joint_count']==134
                        and draft['schema']=='ms_fullframe_pose2d_rule_draft_v2',
                        'source mismatch '+sid)
                seen.add(sid)
                counts.update(e['support']['signal'] for e in draft['events'])
                types.update(e['text'] for e in draft['events'])
    require(rows and seen==rows.keys(),'some IDs missing from manifest or empty probe')
    return dict(matched=len(seen),packs=len(needed),source_events=sum(counts.values()),
                unique_event_texts=len(types),signals=counts)


if __name__=='__main__':
    print(json.dumps(audit(*sys.argv[1:]),indent=2,sort_keys=True))
