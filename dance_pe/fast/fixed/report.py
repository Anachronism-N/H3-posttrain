"""Paired clip-level estimates. Never auto-delete captions or publish a new skill."""

import statistics
from collections import Counter

import numpy as np

from .attributes import rate as ratio
from .attributes import summarize
from .score import screen


def totals(rows):
    def count(k):
        return sum(s[k] for s in rows)

    def lengths(k):
        return sum(len(s[k]) for s in rows)

    n = count("n_ref")
    m = count("n_claim")
    hit = count("matches")
    return dict(
        attributes=summarize([r["attributes"] for r in rows]),
        refs=n,
        claims=m,
        matches=hit,
        mean_f1=statistics.mean(r["f1"] for r in rows) if rows else None,
        precision=ratio(hit, m),
        recall=ratio(hit, n),
        parsed_fraction=ratio(m, m + count("untyped")),
        untyped=count("untyped"),
        missing_actions=lengths("missing_actions"),
        extra_actions=lengths("extra_actions"),
        order_loss=count("order_loss"),
        spatial_loss=count("spatial_loss"),
        detail_hits=count("detail_hits"),
        detail_refs=count("detail_refs"),
        landmark_refs=count("n_landmarks"),
        landmark_hits=count("n_landmarks") - lengths("missed_pose"),
        landmark_recall=ratio(
            count("n_landmarks") - lengths("missed_pose"), count("n_landmarks")
        ),
        pose_hits=count("pose_hits"),
        pose_refs=lengths("pose_supported"),
        pose_recall=ratio(count("pose_hits"), lengths("pose_supported")),
    )


def compare(results):
    """Compare the same clips. Hold the baseline on ambiguity or missing evidence."""
    invalid = {
        k: {s: r[s]["invalid"] for s in r if "invalid" in r[s]}
        for k, r in results.items()
        if any("invalid" in row for row in r.values())
    }
    no_ref = sorted(k for k, r in results.items() if not r["baseline"]["n_ref"])
    usable = {k: r for k, r in results.items() if k not in invalid and k not in no_ref}
    summary = {
        side: totals([r[side] for r in usable.values()])
        for side in ("baseline", "candidate")
    }
    a, b = summary["baseline"], summary["candidate"]
    screens = {k: screen(pair) for k, pair in results.items()}
    counts = Counter(screens.values())
    diff = np.array(
        [r["candidate"]["f1"] - r["baseline"]["f1"] for r in usable.values()]
    )
    reasons = ["invalid_extraction"] if invalid else []
    ci = None
    if len(diff):
        rng = np.random.default_rng(29)
        means = [rng.choice(diff, (100, len(diff))).mean(axis=1) for _ in range(20)]
        ci = np.quantile(np.concatenate(means), [0.025, 0.975]).tolist()
    if len(diff) < 10 or len(usable) < 0.9 * len(results):
        reasons.append("too_few_evaluable_clips")
    if ci is None or ci[0] <= 0:
        reasons.append("no_clear_paired_gain")
    if not (a["pose_refs"] or a["landmark_refs"]):
        reasons.append("no_pose_support")
    if counts["candidate"] <= counts["baseline"]:
        reasons.append("no_lead_after_abstention")
    for key in ("order_hits", "direction_hits"):
        if b["attributes"][key] < a["attributes"][key]:
            reasons.append("check_" + key)
    for key in (
        "precision",
        "recall",
        "landmark_hits",
        "pose_hits",
        "detail_hits",
    ):
        if a[key] is None or b[key] is None or b[key] < a[key]:
            reasons.append("check_" + key)
    for key in ("spatial_loss", "order_loss"):
        if b[key] > a[key]:
            reasons.append("more_" + key)
    return dict(
        **summary,
        n=len(results),
        screen_counts=dict(counts),
        uncertain=[k for k, v in screens.items() if v == "uncertain"],
        n_paired=len(diff),
        no_reference=no_ref,
        invalid=invalid,
        delta_mean_f1=float(diff.mean()) if len(diff) else None,
        ci95=ci,
        wins=int((diff > 0).sum()),
        ties=int((diff == 0).sum()),
        losses=int((diff < 0).sum()),
        recommendation="keep_baseline" if reasons else "review_candidate",
        reasons=reasons,
    )
