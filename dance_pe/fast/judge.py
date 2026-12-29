"""Evaluate the candidate caption against independently sampled RGB frames."""

import json
from pathlib import Path

from dance_pe.model import save

from .generate import SKILLS, arguments, batch, load, request

WEIGHTS = (30, 25, 15, 15, 10, 5)


def validate(result):
    if not isinstance(result, dict):
        raise TypeError("Expected a judge object")
    scores = result["scores"]
    if len(scores) != 6 or any(type(x) != int or not 1 <= x <= 5 for x in scores):
        raise ValueError("Six integer scores from 1 to 5 required")
    errors = result["errors"]
    if not isinstance(errors, list) or len(errors) > 3:
        raise ValueError("Expected at most 3 errors")
    for e in errors:
        a, b = e["frames"]
        if (
            type(a) != int
            or type(b) != int
            or not 0 <= a <= b <= 80
            or e["severity"] not in ("major", "minor")
            or not e["type"]
            or not e["evidence"]
        ):
            raise ValueError("Invalid error evidence")


def grade(folder, row, skill, cache):
    prompt = skill + "\nCandidate caption: " + json.dumps(row["caption"])
    frames = load(folder / "input.json")["judge"]
    receipt = request(prompt, validate, cache, folder, frames)
    result = receipt["result"]
    return {
        **row,
        "judge": receipt,
        "scores": result["scores"],
        "errors": result["errors"],
        "total": sum(x * w for x, w in zip(result["scores"], WEIGHTS)) / 100,
        "major": any(e["severity"] == "major" for e in result["errors"]),
    }


def main():
    p = arguments(__doc__)
    p.add_argument("--captions", type=Path, required=True)
    args = p.parse_args()
    skill = (SKILLS / "judge.md").read_text()
    rows = load(args.captions)
    results = batch(
        args.ids.read_text().split(),
        lambda s: grade(args.inputs / s, rows[s], skill, args.out / "cache"),
        args.workers,
    )
    save(args.out / "judged.json", results)


if __name__ == "__main__":
    main()
