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
from . import open_review
from .observe import decode, observe, parse, prompts
from .pose import corroborate, landmarks
from .report import compare
from .review import binding, write_review
from .score import score
from .signals import cues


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
        root / "fixed/review.html",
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
        with np.load(io.BytesIO(raw)) as p:
            windows = cues(p, frames)
        try:
            receipt = observe(folder, frames, instructions, out / "cache")
        except gen.InvalidObservation as exc:
            return dict(events=[], pose=[], signals=windows, invalid=str(exc))
        events = decode(receipt["result"], frames=frames)
        with np.load(io.BytesIO(raw)) as p:
            checks = corroborate(p, ms, events)
            inventory = landmarks(p, ms)
        return dict(
            events=events,
            pose=checks,
            landmarks=inventory,
            signals=windows,
            receipt=receipt,
        )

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
    id_only = []
    for k, ms in records.items():
        if k not in rows:
            raise ValueError(
                f"Missing original clip ID {k} in {path}. Do not join by display number."
            )
        if "video_sha256" not in rows[k]:
            id_only.append(k)
        for field in ("video_sha256", "pose_sha256"):
            if field in rows[k] and rows[k][field] != ms[field]:
                raise ValueError(f"Mismatched {field} for {k}")
        cap = rows[k]["caption"]
        gen.validate_caption({"caption": cap})
        values[k] = cap
    if id_only:
        print(
            f"Warning: {len(id_only)} captions in {path} have no video hash. Verify original IDs."
        )
    return values, id_only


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
    p.add_argument(
        "--open-budget",
        type=int,
        help="Extra anonymous paired video checks (default min(4, N//5), 0 for human-only checks)",
    )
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
    baseline, old_ids = read_captions(a.baseline, records)
    candidate, new_ids = (
        read_captions(a.candidate, records) if a.candidate else (None, [])
    )
    id_only = dict(baseline=old_ids, candidate=new_ids)
    skill = None if candidate else (a.skill or gen.SKILLS / "caption/r5.md").read_text()
    n = len(ids)
    extra = min(4, n // 5) if a.open_budget is None else a.open_budget
    if not 0 <= extra <= n:
        p.error("--open-budget must lie between 0 and the selected clip count")
    budget = dict(
        clips=n,
        video_reference=n,
        video_candidate=0 if candidate else n,
        text=2 * n,
        video_open=extra,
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
    inst["open"] = (gen.SKILLS / "open_review.md").read_text()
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
            id_only=id_only,
            skill=skill,
            budget=budget,
        ),
    )
    bank = reference(a.data, out, inputs, records, inst["video"], a.workers)
    if all("invalid" in b for b in bank.values()):
        raise ValueError(
            "All video observations failed. Inspect bank.json before further inference."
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
    report.update(
        bank_sha256=digest(bank), judge_sha256=digest(settings), id_only=id_only
    )
    save(run / "judged.json", results)
    tags, selected = open_review.route(results, bank, extra)
    # Let human voters see the same hand evidence regardless of model routing.
    details = gen.batch(
        ids,
        lambda k: open_review.cached_panels(
            out,
            k,
            inputs / k,
            a.data / "videos" / (k + ".mp4"),
            records[k]["video_sha256"],
            bank[k]["signals"].get("crops", []),
        ),
        a.workers,
    )
    detail_hash = digest(
        {
            k: {str(f): hashlib.sha256(jpg).hexdigest() for f, jpg in panels.items()}
            for k, panels in details.items()
        }
    )
    freeze(out / "detail_hash.json", detail_hash)
    report["detail_sha256"] = detail_hash
    checked = (
        gen.batch(
            list(selected),
            lambda k: open_review.inspect(
                k, results[k], inputs / k, out, details[k], inst["open"]
            ),
            a.workers,
        )
        if selected
        else {}
    )
    save(run / "open.json", dict(flags=tags, selected=selected, reviews=checked))
    evidence = open_review.summarize(checked)
    report.update(
        open_review=evidence, selection=selected, metric_screen=report["recommendation"]
    )
    # Both sorts of discrepancies matter. Open evidence can challenge even
    # a lower fixed F1. Neither automatic channel is allowed to select a skill.
    if any(
        evidence.get(k)
        for k in ("invalid", "candidate_risk", "candidate_gain", "both_missed")
    ):
        report["recommendation"] = "review_open_evidence"
    report["review_id"] = binding(report, results, checked, a.name)
    save(run / "summary.json", report)
    print(json.dumps(report, indent=2))
    write_review(
        run / "review.html",
        inputs,
        results,
        bank,
        report["review_id"],
        checked,
        tags,
        details,
    )
    print("Review files in", run)


if __name__ == "__main__":
    main()
