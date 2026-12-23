"""Validate the nine-song comparison and reproduce the descriptive results."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
METHODS = ("Harness", "Self-Refine", "ReAct", "Workflow")


def summarize(rows, expected_ids):
    ids = [row["song_id"] for row in rows]
    if len(ids) != 9 or len(set(ids)) != 9 or set(ids) != expected_ids:
        raise ValueError("Expected the nine distinct Harness/ReAct song IDs")
    scores = {method: [] for method in METHODS}
    first, second = Counter(), Counter()
    margins = {}
    for row in rows:
        song = row["song_id"]
        values = {method: int(row[method]) for method in METHODS}
        ranking = sorted(METHODS, key=values.get, reverse=True)
        if not (values[ranking[0]] > values[ranking[1]] > values[ranking[2]]):
            raise ValueError(f"{song} has a tie affecting first or second place")
        if ranking[1] != row["runner_up"]:
            raise ValueError(f"{song} runner-up disagrees with scores")
        first[ranking[0]] += 1
        second[ranking[1]] += 1
        for method, value in values.items():
            scores[method].append(value)
        best_baseline = max(values[m] for m in METHODS if m != "Harness")
        margins[song] = values["Harness"] - best_baseline
    return {
        "n_songs": len(rows),
        "n_song_method_scores": len(rows) * len(METHODS),
        "methods": {
            m: {
                "mean": round(mean(scores[m]), 2),
                "first": first[m],
                "second": second[m],
            }
            for m in METHODS
        },
        "harness_minus_best_baseline_per_song": {
            "margins": margins,
            "min": min(margins.values()),
            "mean": round(mean(margins.values()), 2),
            "max": max(margins.values()),
        },
    }


if __name__ == "__main__":
    # Only the song IDs are shared with the model-judged comparison.
    pairs = json.loads((HERE.parent / "l1l3_pairs.json").read_text(encoding="utf-8"))
    expected = {r["song"] for r in pairs["rows"] if r["baseline"] == "RA"}
    with (HERE / "scores.csv").open(encoding="utf-8", newline="") as source:
        result = summarize(list(csv.DictReader(source)), expected)
    print(json.dumps(result, indent=2))
