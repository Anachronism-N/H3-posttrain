"""Offline structural interventions on a frozen bank or on real 2-D pose traces.

These measure sensitivity given controlled event extraction. No caption model,
human preference label or downstream video quality is evaluated here.
"""

import argparse
import io
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from ..generate import load, validate_ids
from ..metrics.skeleton import extract
from ..prepare import load_ms, verified
from .calibrate import METRICS, prediction
from .observe import ACTIONS, MAX_EVENTS
from .pose import CHANNELS
from .score import score


def traces(data):
    ids = (data / "dev.txt").read_text().split()
    validate_ids(ids)
    ms = load_ms(data / "ms42.jsonl", ids)
    seen = set()
    labels = {v: k for k, v in CHANNELS.items()}
    for k in ids:
        sha = ms[k]["video_sha256"]
        if sha in seen:
            raise ValueError("Duplicate source video")
        seen.add(sha)
        raw = verified(data / "poses" / (k + ".npz"), ms[k]["pose_sha256"])
        with np.load(io.BytesIO(raw)) as pose:
            events = extract(pose, ms[k])["events"]
        ref = []
        for e in events:
            if e["side"] != "U" and not e["stable"]:
                continue
            channel = e["ch"]
            target = "?"
            if channel in ("lean", "armX"):
                action = "lean" if channel == "lean" else "arm_sweep"
                target = "to_" + e["sign"]
            else:
                action = labels.get((channel, e["sign"]))
            if action:
                ref.append(
                    dict(
                        start=e["start"],
                        end=e["end"],
                        action=action,
                        target=target,
                        screen="?",
                    )
                )
        yield ref


def interventions(events):
    # Keep the earliest occurrence per concept. Reserve one slot for insertions.
    distinct = {}
    for e in sorted(events, key=lambda x: (x["start"], x["end"])):
        if e["action"] != "other":
            distinct.setdefault(e["action"], e)
    video = list(distinct.values())[: MAX_EVENTS - 1]
    if not video:
        return
    claims = [
        dict(phase=i + 1, action=e["action"], target=e["target"], screen=e["screen"])
        for i, e in enumerate(video)
    ]
    yield "unchanged", video, claims, claims
    yield "omission", video, claims, claims[:-1]
    if len(video) > 1:
        yield "reference_omission", video[:-1], claims, claims[:-1]
    extra = next(
        a for a in ACTIONS if a not in {x["action"] for x in video} and a != "other"
    )
    for action, kind in ((extra, "insertion"), ("other", "untyped_detail")):
        altered = claims + [
            dict(phase=len(claims) + 1, action=action, target="?", screen="?")
        ]
        yield kind, video, claims, altered
    for i, j in combinations(range(len(video)), 2):
        if video[i]["end"] <= video[j]["start"]:
            altered = claims.copy()
            altered[i], altered[j] = claims[j], claims[i]
            yield (
                "order_swap",
                video,
                claims,
                [dict(e, phase=f + 1) for f, e in enumerate(altered)],
            )
            break
    for i, e in enumerate(claims):
        if e["target"] in ("to_left", "to_right"):
            for target, kind in (
                (
                    "to_right" if e["target"] == "to_left" else "to_left",
                    "direction_flip",
                ),
                ("?", "direction_erased"),
            ):
                altered = claims.copy()
                altered[i] = dict(e, target=target)
                yield kind, video, claims, altered
            break


def run(samples):
    totals = defaultdict(lambda: {m: Counter() for m in METRICS})
    n = 0
    for events in samples:
        n += 1
        for kind, v, original, altered in interventions(events):
            pose = [{"status": "not_measured"} for _ in v]
            pair = dict(
                baseline=score(v, original, pose), candidate=score(v, altered, pose)
            )
            for metric, counts in totals[kind].items():
                counts[prediction(pair, metric)] += 1
    return dict(clips=n, comparisons=dict(totals))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--data", type=Path, help="Use the dev.txt pose traces")
    group.add_argument("--bank", type=Path, help="Use an existing bank.json")
    args = p.parse_args()
    samples = (
        traces(args.data)
        if args.data
        else (row["events"] for row in load(args.bank).values())
    )
    print(json.dumps(run(samples), indent=2))


if __name__ == "__main__":
    main()
