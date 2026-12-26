"""Full-corpus English MotionScript sidecar preceding visual annotation. No filtering."""

import argparse
import gzip
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .model import encode, save
from .motion import english


def english_row(row, shard, number):
    events = english(row)
    if len(events) != len(row["events"]) + len(row["extra"]):
        raise ValueError("Dropped motion")
    keys = {e["id"] for e in events}
    if len(keys) != len(events):
        raise ValueError("Duplicate key")
    if any(not (0 <= e["f"][0] <= e["f"][1] <= 80) for e in events):
        raise ValueError(row["id"])
    # Keep raw measurements by reference to their exact source shard and row.
    return {
        "id": row["id"],
        "split": row["split"],
        "fps": row["fps"],
        "frames": row["frame_count"],
        "video_sha256": row["video_sha256"],
        "pose_sha256": row["pose_sha256"],
        "pose_archive": row["pose_archive"],
        "ms42": {"shard": shard, "line": number},
        "motion": events,
        "relations": row["relations"],
        "active_intervals": row["active_intervals"],
    }


def one(arg):
    src, out = arg
    dest = out / src.name
    stats = dest.with_suffix(".stats.json")
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    if dest.exists() and stats.exists():
        old = json.loads(stats.read_text())
        if (
            old["source_hash"] == sha
            and old["sha256"] == hashlib.sha256(dest.read_bytes()).hexdigest()
        ):
            return old
        raise ValueError("Existing English file mismatch " + src.name)
    tmp = dest.with_suffix(".tmp")
    counts = Counter()
    with gzip.open(src, "rb") as f, gzip.open(tmp, "wb", compresslevel=3) as g:
        for i, line in enumerate(f, 1):
            row = json.loads(line)
            e = english_row(row, src.name, i)
            g.write((encode(e) + "\n").encode())
            counts["clips"] += 1
            counts[e["split"]] += 1
            counts["source"] += len(row["events"])
            counts["extra"] += len(row["extra"])
            counts["empty"] += int(not e["motion"])
    os.replace(tmp, dest)
    info = {
        "name": src.name,
        "source_hash": sha,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "counts": dict(counts),
    }
    save(stats, info)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ms", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    src = sorted((a.ms / "data").glob("pose_*.jsonl.gz"))
    stats = Counter()
    manifest = []
    with ProcessPoolExecutor(a.workers) as pool:
        for item in pool.map(one, [(path, a.out) for path in src]):
            stats.update(item["counts"])
            manifest.append(item)
            print(len(manifest), stats["clips"], flush=True)
    ref = json.loads((a.ms / "summary.json").read_text())
    assert all(stats[k] == v for k, v in ref["split"].items())
    assert all(stats[k] == ref["totals"][k] for k in ["source", "extra"])
    # The source display text excludes flagged extras. English evidence retains them.
    missing = json.loads((a.ms / "no_timed.json").read_text())
    assert len(missing) == ref["totals"]["no_timed"]
    assert stats["empty"] == sum(extra_count == 0 for _, _, _, extra_count in missing)
    stats["only_flagged_extras"] = len(missing) - stats["empty"]
    save(a.out / "summary.json", {"stats": dict(stats), "shards": manifest})
