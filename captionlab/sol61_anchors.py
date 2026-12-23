"""Reconstruct SOL61 sentence evidence from timed 2-D events. No model calls."""
import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import re
from statistics import median
import tarfile

from .io import file_sha, loads, object_sha, text_sha, write_json
from .sol61 import _ID, _SHA, _rows, _validate_row
from .sol61_i2v import VERSION


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sentences(row):
    """Resolve exact character offsets, never split by commas or by word count."""
    body = row["motion_caption"].split("\n", 1)[1]
    base = len(row["motion_caption"]) - len(body)
    spans = list(re.finditer(r'\S.*?(?:[.!?](?=\s|$)|$)', body))
    require(len(spans) == row["sents"] == len(row["gestures"]) > 0, "ambiguous sentence split")
    require(" ".join(m[0] for m in spans) == body, "unexpected sentence whitespace")
    return [dict(s=i, offset=base+m.start(), text=m[0]) for i, m in enumerate(spans, 1)]


def reconstruct(raw, ms, pts):
    """Hypothesis tested against the original per-window ordered Chinese log, per clip."""
    windows = raw["plan"]["windows"]
    bins = [[] for _ in windows]
    seen = set()
    for e in raw["draft"]["events"]:
        start, end = e["start"], e["end"]
        fs = e["support"]["frame_indices"]
        require(fs and all(type(i) is int and 0 <= i < len(pts) for i in fs)
                and fs == sorted(set(fs)) and pts[fs[0]] == start and pts[fs[-1]] == end
                and [pts[i] for i in fs] == e["support"]["times"], "event support mismatch")
        require(e["event_id"] not in seen, "duplicate event")
        seen.add(e["event_id"])
        hits = [j for j, w in enumerate(windows) if w["start"] <= (start+end)/2 < w["end"]]
        require(len(hits) == 1, "unassigned or ambiguous event midpoint")
        bins[hits[0]].append(e)
    nonempty = [(w, b) for w, b in zip(windows, bins) if b]
    require(len(nonempty) == len(ms["target_windows"]), "window count mismatch")
    events = []
    for j, ((win, items), target) in enumerate(zip(nonempty, ms["target_windows"])):
        require(all(win[k] == target[k] for k in ("start", "end")), "window time mismatch")
        items.sort(key=lambda e: (e["start"], e["end"], e["text"]))
        require(" ".join(e["text"] for e in items) == target["caption"], "ordered log mismatch")
        for i, e in enumerate(items):
            events.append(dict(ref=f"w{j}e{i}", raw_id=e["event_id"], log=e["text"],
                               frames=e["support"]["frame_indices"]))
    return events


def align(row, ms, raw):
    uid, split, sha = row["id"], row["split"], row["source_group_id"]
    _validate_row(row, split)
    require(row["caption_version"] == VERSION and row["gate"] and _SHA.fullmatch(sha), "not gated SOL61")
    m = raw["manifest"]
    for source in (ms, m, raw["plan"], raw["draft"]):
        require((source["id"], source["split"]) == (uid, split), "source identity mismatch")
    require(ms["source_group_id"] == ms["video_sha256"] == m["video_sha256"] ==
            raw["plan"]["source_video_sha256"] == raw["draft"]["source"]["video_sha256"] == sha,
            "source video hash mismatch")
    pts = m["times"]
    require(len(pts) == m["frame_count"] and pts == sorted(set(pts)) and pts[0] == 0
            and m["frame_indices"] == list(range(len(pts))) and all(map(math.isfinite, pts)),
            "bad frame clock")
    events = reconstruct(raw, ms, pts)
    spans = sentences(row)
    pos = {e["ref"]: i for i, e in enumerate(events)}
    cursor = 0
    for s, g in zip(spans, row["gestures"]):
        end = pos.get(g["to"], -1)
        require(g["s"] == s["s"] and pos.get(g["from"]) == cursor <= end,
                "gesture gaps, overlaps or unknown event")
        chunk = events[cursor:end+1]
        frames = sorted({i for e in chunk for i in e["frames"]})
        windows = ms["target_windows"]
        left, right = [int(item["ref"][1:].split("e")[0]) for item in (chunk[0], chunk[-1])]
        s.update(events=chunk, frames=frames, support_s=[pts[frames[0]], pts[frames[-1]]],
                 window_s=[windows[left]["start"], windows[right]["end"]])
        cursor = end+1
    require(cursor == len(events), "omitted trailing events")
    return dict(schema="sol61.sentence_support.v1", id=uid, split=split, source_group_id=sha,
                motion_caption=row["motion_caption"], caption_sha256=text_sha(row["motion_caption"]),
                ms_sha256=object_sha(ms), raw_sha256=object_sha(raw), times=pts,
                sentences=spans, exact_action_boundaries=False, semantic_verification=False)


def selected(path, ids, split):
    out = {}
    for r in _rows(path):
        if r["split"] == split and r["id"] in ids:
            require(r["id"] not in out, "duplicate ID")
            out[r["id"]] = r
    return out


def pack_index(manifest, split, ids=None, packs=None):
    index = {}
    for r in _rows(manifest):
        digest = r["original_metadata_archive_sha256"]
        uid = r["id"]
        if (r["split"] != split or (ids is not None and uid not in ids)
                or (packs is not None and digest not in packs)):
            continue
        require(_ID.fullmatch(uid) and _SHA.fullmatch(digest) and uid not in index,
                "invalid or duplicate manifest ID")
        require(r["original_metadata_member"] == f"{split}/{uid}.json", "member path mismatch")
        index[uid] = r
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--ids", type=Path, help="One SOL61 ID per line")
    p.add_argument("--split", choices=["train", "val", "test"], required=True)
    p.add_argument("--list-packs", action="store_true")
    for name in ("captions", "ms", "packs", "out"):
        p.add_argument("--"+name, type=Path)
    a = p.parse_args()
    ids = set(a.ids.read_text().split()) if a.ids else None
    if a.list_packs:
        if not ids:
            p.error("--list-packs needs --ids")
        idx = pack_index(a.manifest, a.split, ids)
        require(ids == set(idx), "IDs missing in manifest for requested split")
        for digest in sorted({r["original_metadata_archive_sha256"] for r in idx.values()}):
            print("raw_motionscript_packs/"+digest+".tar")
        return
    if not all([a.packs, a.captions, a.ms, a.out]):
        p.error("Supply --packs, --captions, --ms and --out")
    paths = {x.stem: x for x in a.packs.glob("*.tar") if _SHA.fullmatch(x.stem)}
    idx = pack_index(a.manifest, a.split, ids, paths.keys())
    require(idx and (ids is None or ids == set(idx)), "missing packs or wrong split")
    captions = selected(a.captions, idx, a.split)
    ms = selected(a.ms, idx, a.split)
    groups = defaultdict(list)
    for uid, r in idx.items():
        groups[r["original_metadata_archive_sha256"]].append(uid)
    a.out.mkdir(parents=True, exist_ok=False)
    failures = {}
    coarse, fine, shared, membership = [], [], Counter(), Counter()
    for digest, targets in sorted(groups.items()):
        require(file_sha(paths[digest]) == digest, "raw pack SHA mismatch")
        with tarfile.open(paths[digest], "r:") as tar:
            for uid in targets:
                if uid not in captions or uid not in ms or not captions[uid]["gate"]:
                    failures[uid] = "missing source or failed gate"
                    continue
                raw = tar.extractfile(idx[uid]["original_metadata_member"]).read()
                require(hashlib.sha256(raw).hexdigest() == idx[uid]["original_metadata_sha256"],
                        "raw member SHA mismatch")
                try:
                    packet = align(captions[uid], ms[uid], loads(raw.decode()))
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    failures[uid] = str(exc)
                    continue
                write_json(a.out/(uid+".json"), packet)
                spans = packet["sentences"]
                for key, dest in (("window_s", coarse), ("support_s", fine)):
                    pairs = [tuple(s[key]) for s in spans]
                    shared[key] += len(set(pairs)) < len(pairs)
                    dest.extend(round(end-start, 6) for start, end in pairs)
                per_frame = Counter(i for s in spans for i in s["frames"])
                membership.update(per_frame[i] for i in range(len(packet["times"])))
    report = dict(selected=len(idx), aligned=len(idx)-len(failures),
                  counts=dict(Counter(failures.values())), rejected=failures)
    if fine:
        report.update(sentences=len(fine), coarse_median_s=median(coarse), support_median_s=median(fine),
                      shorter_sentences=sum(a1>b1 for a1, b1 in zip(coarse, fine)),
                      frame_membership=dict(membership), duplicate_interval_clips=dict(shared))
    write_json(a.out/"_report.json", report)
    print({k:v for k,v in report.items() if k != "rejected"})


if __name__ == "__main__":
    main()
