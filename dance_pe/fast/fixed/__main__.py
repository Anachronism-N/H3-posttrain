"""One low-budget comparison on a deterministic subset of the development split."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

from dance_pe.model import save

from .. import generate as gen
from ..prepare import dense_frames, load_ms, prepare, verified
from .observe import decode, observe, parse, prompts
from .pose import corroborate, landmarks
from .report import compare
from .review import write_review
from .score import score


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def freeze(path, value):
    if path.exists():
        if gen.load(path) != value:
            raise ValueError(f"{path} changed. Use a new run name or output directory.")
    else:
        save(path, value)


def select(data, ids, limit):
    dev = (data / "dev.txt").read_text().split()
    test = (data / "test.txt").read_text().split()
    gen.validate_ids(dev + test)
    pool = ids.read_text().split() if ids else dev
    gen.validate_ids(pool)
    if not set(pool) <= set(dev) or limit < 1:
        raise ValueError("Use development IDs and a positive limit")
    ms = load_ms(data / "ms42.jsonl", dev + test)
    if len({m["video_sha256"] for m in ms.values()}) != len(ms):
        raise ValueError("Duplicate video hash within or across splits")
    return {s: ms[s] for s in sorted(pool, key=digest)[:limit]}


def sources():
    root = Path(__file__).resolve().parents[1]
    files = [
        *root.glob("fixed/*.py"),
        root / "metrics/skeleton.py",
        root / "features.py",
        root / "generate.py",
        root / "prepare.py",
        root.parent / "motion.py",
    ]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def setup(data, out, records):
    """Rebuild only missing inputs. Verify persisted input bytes before reuse."""
    inputs = out / "inputs"
    freeze(
        out / "dataset.json",
        dict(code=sources(), rows={k: digest(v) for k, v in records.items()}),
    )
    hashes = {}
    for k, ms in records.items():
        d = inputs / k
        if not (d / "input.json").exists():
            prepare(ms, data / "videos", data / "poses", d, fixed=True)
        info = gen.load(d / "input.json")
        frames = info["frames"]
        if (
            info["id"] != k
            or info["video_sha256"] != ms["video_sha256"]
            or info["pose_sha256"] != ms["pose_sha256"]
            or info["judge"] != frames
            or frames != dense_frames([int(i) for i in info["extra"]])
        ):
            raise ValueError(f"Mismatched input for {k}")
        hashes[k] = digest(
            [
                info,
                [
                    hashlib.sha256((d / f"{f}.jpg").read_bytes()).hexdigest()
                    for f in frames
                ],
            ]
        )
    freeze(out / "frames.json", hashes)
    return inputs


def reference(data, out, inputs, records, instructions, workers):
    """One caption-blind VLM observation per video across all candidates."""

    def watch(k):
        folder = inputs / k
        frames = gen.load(folder / "input.json")["frames"]
        ms = records[k]
        raw = verified(data / "poses" / (k + ".npz"), ms["pose_sha256"])
        try:
            receipt = observe(folder, frames, instructions, out / "cache")
        except gen.InvalidObservation as exc:
            return dict(events=[], pose=[], invalid=str(exc))
        events = decode(receipt["result"], frames=frames)
        with np.load(io.BytesIO(raw)) as p:
            checks = corroborate(p, ms, events)
            inventory = landmarks(p, ms)
        return dict(events=events, pose=checks, landmarks=inventory, receipt=receipt)

    path = out / "bank.json"
    if not path.exists() and (out / "bank_hash.json").exists():
        raise ValueError("Missing frozen bank. Restore the file or use a new --out.")
    if path.exists():
        bank = gen.load(path)
    else:
        bank = gen.batch(list(records), watch, workers)
        save(path, bank)
    if bank.keys() != records.keys():
        raise ValueError("Reference IDs differ from development sample")
    freeze(out / "bank_hash.json", digest(bank))
    return bank


def read_captions(path, records):
    rows = gen.load(path)
    values = {}
    for k, ms in records.items():
        for field in ("video_sha256", "pose_sha256"):
            if field in rows[k] and rows[k][field] != ms[field]:
                raise ValueError(f"Mismatched {field} for {k}")
        cap = rows[k]["caption"]
        gen.validate_caption({"caption": cap})
        values[k] = cap
    return values


def evaluate(texts, bank, instructions, cache, workers):
    def work(k):
        caption = texts[k]
        record = bank[k]
        raw = {}
        events = []
        if "invalid" in record:
            raw["invalid"] = "video: " + record["invalid"]
        elif any(v["action"] != "other" for v in record["events"]):
            try:
                receipt = parse(caption, instructions, cache)
                events = decode(receipt["result"], caption=caption)
                raw["receipt"] = receipt
            except gen.InvalidObservation as exc:
                raw["invalid"] = "text: " + str(exc)
        return dict(
            caption=caption,
            events=events,
            **raw,
            **score(
                record["events"], events, record["pose"], record.get("landmarks", {})
            ),
        )

    return gen.batch(list(texts), work, workers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out", "baseline"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--ids", type=Path, help="Optional subset of dev.txt")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--name", default="dense-r5")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan",
        action="store_true",
        help="Check split/IDs and print the cold request budget only",
    )
    mode.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build the shared dense inputs on CPU",
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--candidate",
        type=Path,
        help="Use existing captions instead of generating a new candidate",
    )
    source.add_argument(
        "--skill", type=Path, help="Only the generator skill may change (default R5)"
    )
    a = p.parse_args()
    gen.validate_ids([a.name])
    if a.workers < 1:
        p.error("Positive worker count required")
    records = select(a.data, a.ids, a.limit)
    ids = list(records)
    baseline = read_captions(a.baseline, records)
    candidate = read_captions(a.candidate, records) if a.candidate else None
    skill = None if candidate else (a.skill or gen.SKILLS / "caption/r5.md").read_text()
    n = len(ids)
    budget = dict(
        clips=n, video_reference=n, video_candidate=0 if candidate else n, text=2 * n
    )
    print("Cold initial requests (before cache hits and retries)", budget, flush=True)
    if a.plan:
        print("IDs", *ids)
        return
    out = a.out
    inputs = setup(a.data, out, records)
    if a.prepare_only:
        print("Prepared", inputs)
        return
    inst = prompts()
    settings = dict(
        model=os.environ["PE_MODEL"],
        revision=os.environ.get("PE_REVISION", ""),
        endpoint_hash=digest(os.environ["PE_BASE_URL"].rstrip("/")),
        instructions=inst,
    )
    freeze(out / "judge.json", settings)
    run = out / "runs" / a.name
    freeze(
        run / "plan.json",
        dict(
            ids=ids,
            baseline=digest(baseline),
            candidate=digest(candidate),
            skill=skill,
            budget=budget,
        ),
    )
    bank = reference(a.data, out, inputs, records, inst["video"], a.workers)
    if not any(any(v["action"] != "other" for v in b["events"]) for b in bank.values()):
        raise ValueError(
            "No scorable reference. Inspect bank.json before further inference."
        )
    cache = out / "cache"
    if candidate is None:
        rows = gen.batch(
            ids, lambda k: gen.generate(inputs / k, skill, cache), a.workers
        )
        save(run / "captions.json", rows)
        candidate = {k: r["caption"] for k, r in rows.items()}
    results = {k: {} for k in ids}
    for side, texts in (("baseline", baseline), ("candidate", candidate)):
        graded = evaluate(texts, bank, inst["text"], cache, a.workers)
        for k in ids:
            results[k][side] = graded[k]
    report = compare(results)
    report.update(bank_sha256=digest(bank), judge_sha256=digest(settings))
    save(run / "judged.json", results)
    save(run / "summary.json", report)
    print(json.dumps(report, indent=2))
    write_review(run / "review.html", inputs, results, bank)
    print("Review files in", run)


if __name__ == "__main__":
    main()
