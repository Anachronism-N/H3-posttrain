"""Recreate MS4.2 evidence and the English PE input from original 16 fps pose NPZs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

from dance_pe.motion import english
from .geometry import geometry, observations
from .refinement import lateral, related
from .signals import extract_events, joint_layout, rule_signals
from .timeline import dense
from .transitions import mark_shared_excursions
from .verify import verify


def build(path):
    payload = path.read_bytes()
    with np.load(io.BytesIO(payload), allow_pickle=False) as source:
        z = {k: source[k] for k in (
            "id", "split", "video_sha256", "joint_layout", "schema", "times",
            "frame_indices", "score", "valid", "tracked", "xy"
        )}
    uid, video_sha = str(z["id"]), str(z["video_sha256"])
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", uid) or path.stem != uid:
        raise ValueError("Expected an ID.npz file matching its embedded ID")
    if not re.fullmatch(r"[0-9a-f]{64}", video_sha):
        raise ValueError("Missing original video SHA-256")
    if json.loads(str(z["joint_layout"]))["names"][:24] != joint_layout()["names"][:24]:
        raise ValueError("Unexpected DWPose joint order")
    x, scores, valid = geometry(z)
    signals, _ = rule_signals(z, valid)
    events = extract_events(z, signals, np.diff(z["times"]) <= .1875)
    # Match the float32 cache used by the spatial pass on the full corpus.
    points = np.empty((81, 24, 4), dtype=np.float32)
    points[:, :, :2] = x[:, :24]
    points[:, :, 2] = scores[:, :24]
    points[:, :, 3] = valid[:, :24]
    base = dict(id=uid, split=str(z["split"]), video_sha256=video_sha,
                pose_sha256=hashlib.sha256(payload).hexdigest(),
                pose_archive=path.name, events=events)
    extra = observations(base, points)
    for feature in lateral(points):
        feature["event_id"] = f"x{len(extra):04d}"
        extra.append(feature)
    mark_shared_excursions(extra)
    row = dense(base, points, extra)
    row["relations"] = related(row)
    verify(row)
    row["english_events"] = english(row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("poses", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Python -O disables the original MS checks")
    if args.out.suffix != ".jsonl":
        p.error("Output must have a .jsonl extension")
    inputs = [f for path in args.poses for f in
              (sorted(path.glob("*.npz")) if path.is_dir() else [path])]
    if not inputs or len({f.stem for f in inputs}) != len(inputs):
        p.error("Expected one or more unique pose IDs")
    tmp = args.out.with_suffix(".jsonl.partial")
    if args.out.exists():
        raise FileExistsError(args.out)
    with tmp.open("x", encoding="utf-8") as writer:
        for path in inputs:
            row = build(path)
            writer.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.rename(args.out)
    print(f"Wrote {len(inputs)} clips")


if __name__ == "__main__":
    main()
