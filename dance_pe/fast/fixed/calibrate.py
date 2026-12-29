"""Check an automatic ranking against blind, clip-matched human choices, offline."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from dance_pe.model import save

from ..generate import load
from .attributes import rate
from .open_review import assignment
from .review import binding
from .score import screen

CHOICES = {"A 更好": "A", "B 更好": "B", "相当": "tie", "无法判断": "unclear"}
METRICS = ("screen", "f1", "concept_f1", "order_recall", "direction_recall")


def wilson(hits, n):
    """Two-sided 95% Wilson interval, one independent decision per clip."""
    if not n:
        return None
    z = 1.959963984540054
    p = hits / n
    a = p + z * z / (2 * n)
    b = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    d = 1 + z * z / n
    return [max(0.0, (a - b) / d), min(1.0, (a + b) / d)]


def prediction(pair, metric):
    if metric == "screen":
        return screen(pair)
    if any("invalid" in row for row in pair.values()):
        return "missing"
    a, b = [
        row["f1"] if metric == "f1" else row["attributes"][metric]
        for row in (pair["baseline"], pair["candidate"])
    ]
    if a is None or b is None:
        return "missing"
    if math.isclose(a, b, abs_tol=1e-12):
        return "tie"
    return "candidate" if b > a else "baseline"


def assess(results, votes, review_id):
    if not isinstance(votes, list) or len(votes) != len(results):
        raise ValueError("Export the whole review page, including unanswered rows")
    seen, labels, skipped = set(), {}, Counter()
    for v in votes:
        clip = v["id"]
        if clip not in results or clip in seen or v.get("review_id") != review_id:
            raise ValueError("Duplicate, stale or unrelated vote")
        seen.add(clip)
        if [v.get("A"), v.get("B")] != assignment(clip, review_id):
            raise ValueError("Incorrect A/B binding")
        if "choice" not in v:
            skipped["unanswered"] += 1
        elif v.get("blind") is not True:
            skipped["unblinded"] += 1
        elif v["choice"] not in CHOICES:
            raise ValueError("Unknown choice")
        else:
            winner = CHOICES[v["choice"]]
            if winner in ("tie", "unclear"):
                skipped[winner] += 1
            else:
                labels[clip] = v[winner]
    n = len(labels)
    counts = Counter(labels.values())
    majority = max(counts.values(), default=0)
    output = {}
    for metric in METRICS:
        by_side = Counter()
        errors = {"tie": [], "missing": [], "uncertain": [], "reversed": []}
        for clip, winner in labels.items():
            pred = prediction(results[clip], metric)
            if pred == winner:
                by_side[winner] += 1
            else:
                errors[pred if pred in errors else "reversed"].append(clip)
        hits = sum(by_side.values())
        called = hits + len(errors["reversed"])
        output[metric] = dict(
            correct=hits,
            errors=errors,
            calls=called,
            coverage=rate(called, n),
            agreement_when_called=rate(hits, called),
            agreement_all_decisive=rate(hits, n),
            ci95=wilson(hits, n),
            correct_by_winner=dict(by_side),
        )
    # Pre-specify ordered F1 with abstention. Never pick
    # the best-looking component after seeing the votes. Abstentions are misses.
    primary = output["screen"]
    reasons = []
    if skipped["unanswered"] or skipped["unblinded"]:
        reasons.append("incomplete_blinding")
    if n < 10 or n < len(results) / 2:
        reasons.append("too_few_decisions")
    if not primary["ci95"] or primary["ci95"][0] <= 0.5:
        reasons.append("inconclusive_agreement")
    if primary["correct"] <= majority:
        reasons.append("no_gain_over_constant_choice")
    return dict(
        review_id=review_id,
        clips=len(results),
        decisive=n,
        winners=dict(counts),
        excluded=dict(skipped),
        majority_agreement=rate(majority, n),
        metrics=output,
        reasons=reasons,
        verdict="diagnostic_only" if reasons else "screen_only",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--votes", type=Path, required=True)
    args = p.parse_args()
    run = args.run
    summary, results, audits = (
        load(run / x) for x in ("summary.json", "judged.json", "open.json")
    )
    token = binding(summary, results, audits["reviews"], run.name)
    if token != summary["review_id"]:
        raise ValueError("Result files have changed since review export")
    result = assess(results, load(args.votes), token)
    save(run / "calibration.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
