"""Validate stage receipts and publish only complete clips. Preserve original split membership."""

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import statistics
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import astra, astra_attributes, detail_guard
from . import astra_client as api
from .model import encode, save


def read(path):
    return json.loads(path.read_text())


@contextmanager
def atomic(dest):
    with tempfile.NamedTemporaryFile(
        dir=dest.parent, delete=False, mode="w", encoding="utf8"
    ) as f:
        try:
            yield f
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, dest)


def validate(d, root, sha, split):
    r = read(d / "final.json")
    uid = d.name
    if (r["model"], r["effort"], r["id"], r["fps"], r["split"], r["video_sha256"]) != (
        api.MODEL,
        api.EFFORT,
        uid,
        16,
        split,
        sha,
    ):
        raise ValueError("Final metadata mismatch " + uid)
    if (
        hashlib.sha256((root / "media" / (uid + ".mp4")).read_bytes()).hexdigest()
        != sha
    ):
        raise ValueError("Video hash mismatch " + uid)
    ms = read(d / "ms.json")
    watch = read(d / "watch.json")
    review = read(d / "review.json")
    flow = read(d / "flow.json")
    checks = read(d / "focus.json")
    lang = read(d / "language.json")
    if any(
        not re.fullmatch(r"(watch|review|grammar)-[a-f0-9]{24}\.json", name)
        for name in r["receipts"]
    ):
        raise ValueError("Invalid receipt name " + uid)
    stages = [read(d / "calls" / name) for name in r["receipts"]]
    if any(
        s["stage"] + "-" + s["sha256"][:24] + ".json" != name
        for s, name in zip(stages, r["receipts"], strict=True)
    ):
        raise ValueError("Receipt key mismatch " + uid)
    if [s["stage"] for s in stages] != ["watch", "review", "grammar"]:
        raise ValueError("Stage order " + uid)
    if any(s["model"] != api.MODEL or s["effort"] != api.EFFORT for s in stages):
        raise ValueError("Model changed " + uid)
    if (
        stages[0]["images"] != 9
        or stages[1]["images"] != 9 + (len(checks) + 3) // 4
        or stages[2]["images"] != 0
    ):
        raise ValueError("Missing image sequence " + uid)
    blind = stages[0]["answer"]
    subject = read(d / "subject.json")
    if (
        astra.parse_observations(blind) != watch
        or r["conditions"] != blind["conditions"]
        or subject != {key: blind[key] for key in ("subject", "conditions")}
    ):
        raise ValueError("Observation receipt differs " + uid)
    if astra.parse_events(stages[1]["answer"]) != review:
        raise ValueError("Review receipt differs " + uid)
    source = [e["text"] for e in review]
    expected, changes = astra.apply_language(source, stages[2]["answer"])
    if (
        source != read(d / "english.json")
        or expected != [e["text"] for e in flow]
        or changes != lang
        or stages[2]["prompt"] != astra.GRAMMAR + encode(list(enumerate(source)))
    ):
        raise ValueError("Language receipt differs " + uid)
    if [k for e in r["events"] for k in range(e["f"][0], e["f"][1] + 1)] != list(
        range(81)
    ):
        raise ValueError("Incomplete time partition " + uid)
    if r["caption"] != " ".join(e["text"] for e in r["events"]) or r[
        "motion_event_count"
    ] != len(ms):
        raise ValueError("Lost events " + uid)
    for orig, edited, e in zip(review, flow, r["events"], strict=True):
        if not orig["f"] == e["f"] == edited["f"] or e["text"] != edited["text"]:
            raise ValueError("Timing or final text changed " + uid)
        if detail_guard.restrict_flow(orig["text"], edited["text"]) != edited["text"]:
            raise ValueError("Unapproved content edit " + uid)
        if e["motion"] != [m["id"] for m in ms if astra.overlaps(e["f"], m["f"])]:
            raise ValueError("Wrong motion links " + uid)
        if e["blind"] != [
            n for n, m in enumerate(watch) if astra.overlaps(e["f"], m["f"])
        ]:
            raise ValueError("Wrong visual links " + uid)
        if e["checks"] != [
            n for n, m in enumerate(checks) if astra.overlaps(e["f"], m["f"])
        ]:
            raise ValueError("Wrong close-up links " + uid)
        if (
            e["uncertainty"] != orig["uncertainty"]
            or bool(e["flags"]) != e["needs_review"]
        ):
            raise ValueError("Missing review note " + uid)
    return r, ms, watch, review, lang, checks


def catalog(root, out):
    db = sqlite3.connect("file:" + str(root / "corpus.sqlite") + "?mode=ro", uri=True)
    byid = {}
    groups = defaultdict(list)
    for uid, seq, split, sha in db.execute(
        "select id,seq,split,sha from clips order by seq"
    ):
        byid[uid] = (seq, split, sha)
        groups[sha].append(uid)
    db.close()
    mixed = {k for k, v in groups.items() if len({byid[u][1] for u in v}) > 1}
    save(
        out / "overlap.json",
        {
            "total_rows": len(byid),
            "distinct_videos": len(groups),
            "cross_split_sha": len(mixed),
            "groups": [
                {
                    "sha256": k,
                    "records": [{"id": u, "split": byid[u][1]} for u in groups[k]],
                }
                for k in sorted(mixed)
            ],
        },
    )
    return byid, mixed


def publish(root, out, baseline=None, freeze=False):
    out.mkdir(parents=True, exist_ok=True)
    byid, mixed = catalog(root, out)
    old = {r["id"]: r for r in map(json.loads, baseline.open())} if baseline else {}
    cases = {}
    for file in ["old.json", "new.json"]:
        if (root / file).is_file():
            cases.update({r["id"]: r["case"] for r in read(root / file)})
    cases.update({uid: r["case"] for uid, r in old.items()})
    for subdir in ("media", "pages"):
        (out / subdir).mkdir(exist_ok=True)
    base = max(cases.values(), default=0)
    items = []
    accepted = set()
    count = Counter()
    splits = defaultdict(list)
    risks = Counter()
    durations = []
    allrows = []
    attributes = []
    for p in sorted((out / "data").glob("*/final.json")):
        uid = p.parent.name
        seq, split, sha = byid[uid]
        n = cases.get(uid, base + seq)
        r, ms, watch, review, lang, checks = validate(p.parent, root, sha, split)
        r.update(case=n, same_rgb_across_splits=sha in mixed)
        old_events = old.get(uid, {}).get("events", [])
        if old_events and old[uid]["video_sha256"] != sha:
            raise ValueError("Control media differs")
        ev = r["events"]
        checks_by_index = {}
        for j, event in enumerate(ev):
            details = astra_attributes.check(event, watch)
            if not details:
                continue
            checks_by_index[j] = details
            attributes.append(
                {
                    "id": uid,
                    "case": n,
                    "split": split,
                    "event_index": j,
                    "f": event["f"],
                    "claims": details,
                }
            )
        count["finger_checks"] += len(checks_by_index)
        count["finger_checks_new"] += sum(
            any(not c["also_named_in_watch"] for c in issues)
            for issues in checks_by_index.values()
        )
        counts = len(ev)
        flagged = sum(bool(e["flags"]) for e in ev)
        count["events"] += counts
        count["english_words"] += len(r["caption"].split())
        count["flagged"] += flagged
        count["motion"] += len(ms)
        count["visual"] += len(watch)
        count["grammar_updates"] += len(lang["accepted"])
        count["grammar_vetoes"] += len(lang["vetoed"])
        count["cross_split_rows"] += int(sha in mixed)
        count["paired"] += int(bool(old_events))
        for e in ev:
            risks.update(e["flags"])
            durations.append(e["f"][1] - e["f"][0] + 1)
        clip = out / "media" / (uid + ".mp4")
        original = root / "media" / clip.name
        if not clip.exists():
            try:
                os.link(original, clip)
            except OSError:
                shutil.copyfile(original, clip)
        elif (
            not clip.samefile(original)
            and hashlib.sha256(clip.read_bytes()).hexdigest() != sha
        ):
            raise ValueError("Review clip mismatch")
        info = {
            "id": uid,
            "case": n,
            "split": split,
            "events": counts,
            "flagged": flagged,
            "baseline": bool(old_events),
            "conditions": r["conditions"],
            "vetoed": len(lang["vetoed"]),
            "edits": len(lang["accepted"]),
            "finger_checks": len(checks_by_index),
        }
        items.append(info)
        page = out / "pages" / (uid + ".js")
        if freeze or not page.is_file() or p.stat().st_mtime > page.stat().st_mtime:
            proposals = read(p.parent / "calls" / r["receipts"][2])["answer"]["changes"]
            data = {
                "meta": info,
                "ms": ms,
                "watch": watch,
                "review": review,
                "events": ev,
                "old": old_events,
                "language": lang,
                "proposals": proposals,
                "attributes": checks_by_index,
                "focus": checks,
                "caption": r["caption"],
                "same_rgb_across_splits": sha in mixed,
            }
            with atomic(page) as f:
                f.write("window.showClip(" + encode(data) + ");\n")
        allrows.append(r)
        splits[split].append(r)
        accepted.add(uid)
    for filename, arr in [("captions", allrows)] + [
        (k, splits[k]) for k in ("train", "val", "test")
    ]:
        with atomic(out / (filename + ".jsonl")) as f:
            for r in sorted(arr, key=lambda r: r["case"]):
                f.write(encode(r) + "\n")
    with atomic(out / "attribute_review.jsonl") as f:
        for row in sorted(attributes, key=lambda x: (x["case"], x["event_index"])):
            f.write(encode(row) + "\n")
    received = Counter()
    usage = Counter()
    for p in (out / "data").glob("*/calls/*.json"):
        rec = read(p)
        received[rec["stage"]] += 1
        usage.update({k: v for k, v in rec["usage"].items() if isinstance(v, int)})
    if freeze:
        with gzip.open(
            out / "remaining.jsonl.gz.tmp", "wt", encoding="utf8", compresslevel=3
        ) as f:
            for uid, (seq, split, sha) in byid.items():
                if uid not in accepted:
                    f.write(
                        encode(
                            {"id": uid, "seq": seq, "split": split, "video_sha256": sha}
                        )
                        + "\n"
                    )
        os.replace(out / "remaining.jsonl.gz.tmp", out / "remaining.jsonl.gz")
    summary = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": api.MODEL,
        "effort": api.EFFORT,
        "complete": len(accepted),
        "total": len(byid),
        "remaining": len(byid) - len(accepted),
        "split": {k: len(v) for k, v in splits.items()},
        "counts": dict(count),
        "flags": risks,
        "median_frames": statistics.median(durations) if durations else None,
        "stages": received,
        "usage": usage,
        "same_video_in_multiple_splits": len(mixed),
    }
    save(out / "summary.json", summary)
    with atomic(out / "inventory.js") as f:
        f.write(
            "window.inventory="
            + encode(
                {"clips": sorted(items, key=lambda d: d["case"]), "summary": summary}
            )
            + ";\n"
        )
    template = Path(__file__).with_name("astra_review.html")
    if template.exists():
        with atomic(out / "index.html") as f:
            f.write(template.read_text())
    print(encode(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument(
        "--freeze",
        action="store_true",
        help="Rebuild all review pages and export the remaining-ID queue",
    )
    args = p.parse_args()
    publish(**vars(args))
