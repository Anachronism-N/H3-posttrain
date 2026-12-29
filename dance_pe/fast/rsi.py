"""Replay developer-supplied prompt candidates on a fixed development set."""

import statistics
from pathlib import Path

from dance_pe.model import save

from .generate import SKILLS, arguments, batch, generate, load, validate_ids
from .judge import grade


def summarize(rows):
    return {
        "total": statistics.mean(r["total"] for r in rows.values()),
        "major": sum(r["major"] for r in rows.values()),
        "dims": [
            statistics.mean(col) for col in zip(*(r["scores"] for r in rows.values()))
        ],
        "tokens": statistics.mean(r["tokens"] for r in rows.values()),
    }


def accept(old, new):
    return (
        new["total"] - old["total"] >= 0.05 - 1e-9
        and all(new["dims"][i] >= old["dims"][i] for i in (0, 1))
        and new["major"] <= old["major"]
        and new["tokens"] <= old["tokens"] * 1.15
    )


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("Clip IDs differ")
    diffs = [b[k]["total"] - a[k]["total"] for k in a]
    return {
        "delta": statistics.mean(diffs),
        "win": sum(d > 0 for d in diffs),
        "tie": diffs.count(0),
        "loss": sum(d < 0 for d in diffs),
    }


def check_split(dev, test, inputs):
    seen = set()
    for key in dev + test:
        info = load(inputs / key / "input.json")
        if info["id"] != key or info["video_sha256"] in seen:
            raise ValueError("Duplicate or mismatched video")
        seen.add(info["video_sha256"])


def main():
    p = arguments(__doc__)
    p.add_argument("--test-ids", type=Path)
    p.add_argument(
        "--skills",
        type=Path,
        nargs="+",
        default=[SKILLS / "caption" / f"r{i}.md" for i in range(6)],
    )
    a = p.parse_args()
    dev = a.ids.read_text().split()
    test = a.test_ids.read_text().split() if a.test_ids else []
    if a.test_ids and not test:
        raise ValueError("Empty test set")
    validate_ids(dev + test)
    check_split(dev, test, a.inputs)
    cache = a.out / "cache"
    judge = (SKILLS / "judge.md").read_text()
    skills = [path.read_text() for path in a.skills]

    def run(name, ids, i):
        folder = a.out / name
        caps = batch(ids, lambda s: generate(a.inputs / s, skills[i], cache), a.workers)
        save(folder / "captions.json", caps)
        rows = batch(
            ids, lambda s: grade(a.inputs / s, caps[s], judge, cache), a.workers
        )
        save(folder / "judged.json", rows)
        save(folder / "skills.json", {"caption": skills[i], "judge": judge})
        return rows

    best = 0
    current = run("r0", dev, 0)
    history = [{"version": 0, "stats": summarize(current)}]
    for i in range(1, len(skills)):
        rows = run(f"r{i}", dev, i)
        stats = summarize(rows)
        keep = accept(summarize(current), stats)
        history.append(
            {
                "version": i,
                "parent": best,
                "accepted": keep,
                "stats": stats,
                "paired": compare(current, rows),
            }
        )
        if keep:
            best, current = i, rows
        save(a.out / "history.json", history)
    report = {"best": best, "history": history}
    if test:
        base = run("test0", test, 0)
        selected = run("testbest", test, best)
        report["test"] = {
            "baseline": summarize(base),
            "selected": summarize(selected),
            "paired": compare(base, selected),
        }
    save(a.out / "summary.json", report)
    print("Selected candidate", best)


if __name__ == "__main__":
    main()
