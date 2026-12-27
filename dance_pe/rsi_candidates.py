"""Rebuild the PE 3.2 pair cache consumed by the PE 3.3 preference pilot."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from . import model, motion, phases, verify_phases, vision
from .batch import check_uid
from .rsi_trial import read


def cohort(path):
    """The pilot uses case numbers 1..200. Plain batch shards have no case field."""
    cases = set()
    rows = {}
    for index, row in enumerate(read(path), 1):
        n = row.setdefault("case", index)
        if type(n) is not int or n < 1:
            raise ValueError("Expected a positive integer case number")
        if n > 200:
            continue
        uid = check_uid(row["id"])
        if n in cases or uid in rows:
            raise ValueError("Duplicate case or clip ID")
        if row["fps"] != 16:
            raise ValueError("Expected 16 fps")
        cases.add(n)
        rows[uid] = row
    if not rows:
        raise ValueError("No pilot clips")
    return rows


def targets(current, previous, review, english, xy, requested):
    for key in ("id", "video_sha256", "pose_sha256"):
        if current[key] != previous[key]:
            raise ValueError(f"Reference mismatch for {key}")
    for final, event, raw, text in zip(
        current["events"], previous["events"], review, english, strict=True
    ):
        a, _ = vision.interval(event["f"])
        if not (event["f"] == final["f"] == raw["f"]):
            raise ValueError("Incompatible event boundaries")
        info = phases.evidence(xy, event["f"])
        marks = phases.candidates(event, raw["text"], text, info)
        if marks or (current["case"], a) in requested:
            yield event, info, marks


def verify_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Hash mismatch for {path.name}")


def plan(args):
    rows = cohort(args.captions)
    previous = cohort(args.reference) if args.reference else rows
    requested = set()
    if args.review_csv:
        with args.review_csv.open(encoding="utf-8-sig", newline="") as f:
            requested = {(int(r["n"]), int(r["a"])) for r in csv.DictReader(f)}
    jobs = []
    for uid, row in rows.items():
        pose = args.poses / (uid + ".npz")
        verify_file(pose, row["pose_sha256"])
        with np.load(pose, allow_pickle=False) as p:
            if str(p["id"]) != uid or not np.allclose(p["times"], np.arange(81) / 16):
                raise ValueError("Pose ID or timestamps do not match")
            xy = motion.analyze(p)[1]
        raw = args.data / uid
        review = json.loads((raw / "review.json").read_text())
        english = json.loads((raw / "english.json").read_text())
        events = list(targets(row, previous[uid], review, english, xy, requested))
        if events:
            video = args.videos / (uid + ".mp4")
            verify_file(video, row["video_sha256"])
            jobs.append((row, video, events))
    return list(rows.values()), jobs


def produce(folder, row, frames, jobs):
    for event, info, marks in jobs:
        f = event["f"]
        obs = verify_phases.observe(folder, frames, f)
        fix = verify_phases.revise(folder, frames, event, obs, info)
        pair = dict(f=f, n=row["case"], marks=marks, obs=obs, fix=fix,
                    info=info, text=event["text"])
        model.save(folder / f"pair{f[0]}.json", pair)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("captions", "data", "poses", "videos", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--reference", type=Path, help="Earlier captions before the 3.2 checks")
    p.add_argument("--review-csv", type=Path, help="Additional n,a windows from the 3.1 audit")
    p.add_argument("--run", action="store_true", help="Actually query the configured model")
    args = p.parse_args()
    rows, jobs = plan(args)
    count = sum(len(events) for _, _, events in jobs)
    print(f"{len(rows)} clips, {count} candidate windows, {count * 2} requests before cache/retries")
    if not count:
        raise ValueError("No candidate windows found")
    if not args.run:
        return

    # Keep partial jobs resumable via the model request cache. Publish the caption
    # manifest only after all pairs exist, so a failed run cannot change a split.
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "captions.jsonl"
    if manifest.exists():
        raise FileExistsError("Completed or upstream directory. Use a new --out")
    signature = hashlib.sha256(model.encode([
        model.NAME, model.ENDPOINT, rows,
        [(row["id"], events) for row, _, events in jobs]
    ]).encode()).hexdigest()
    stamp = out / "pair_input.json"
    if stamp.exists() and json.loads(stamp.read_text()) != signature:
        raise ValueError("Candidate inputs changed. Use a new --out")
    if not stamp.exists() and any((out / "data").glob("*/pair*.json")):
        raise ValueError("Untracked pair cache. Use a new --out")
    model.save(stamp, signature)
    for row, video, events in jobs:
        produce(out / "data" / row["id"], row, vision.decode(video), events)
    tmp = out / "captions.jsonl.tmp"
    tmp.write_text("".join(model.encode(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(manifest)


if __name__ == "__main__":
    main()
