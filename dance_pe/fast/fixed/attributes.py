"""KPM-Bench eqs. 10–12 adapted to blind video events and quoted text claims.

These are diagnostic components, not MoPE or official benchmark results.
The correspondence for order and direction never uses the attribute scored.
"""

from collections import Counter
from itertools import combinations


def rate(n, d):
    return n / d if d else None


def components(video, text):
    """One observation per unique concept. Ambiguous repeats stay in ordered F1."""
    v = [x for x in video if x["action"] != "other"]
    t = [x for x in text if x["action"] != "other"]
    vc = Counter(x["action"] for x in v)
    tc = Counter(x["action"] for x in t)
    # Do not let the best alignment choose the most convenient direction or order.
    anchors = [x for x in v if vc[x["action"]] == 1]
    common = {x["action"]: x for x in t if tc[x["action"]] == 1}
    counts = Counter(
        concept_refs=len(vc),
        concept_claims=len(tc),
        concept_hits=len(vc.keys() & tc.keys()),
    )
    for a, b in combinations(anchors, 2):
        if a["start"] > b["start"]:
            a, b = b, a
        if a["end"] > b["start"]:
            continue  # The observation cannot establish a strict precedence.
        counts["order_possible"] += 1
        left, right = common.get(a["action"]), common.get(b["action"])
        if left and right:
            counts["order_refs"] += 1
            counts["order_hits"] += int(left["phase"] < right["phase"])
    for a in anchors:
        if a["target"] not in ("to_left", "to_right"):
            continue  # Exclude initial limb position, body facing and endpoints.
        counts["direction_possible"] += 1
        other = common.get(a["action"])
        if other:
            counts["direction_refs"] += 1
            target = other["target"]
            counts["direction_known"] += int(target in ("to_left", "to_right"))
            counts["direction_hits"] += int(target == a["target"])
    return summarize([counts])


def summarize(rows):
    """Micro totals. Always report eligibility and coverage beside accuracy."""
    out = {}
    for name in ("concept", "order", "direction"):
        for suffix in ("hits", "refs", "claims" if name == "concept" else "possible"):
            key = name + "_" + suffix
            out[key] = sum(r.get(key, 0) for r in rows)
    out["direction_known"] = sum(r.get("direction_known", 0) for r in rows)
    out["concept_f1"] = (
        rate(2 * out["concept_hits"], out["concept_refs"] + out["concept_claims"])
        if out["concept_refs"]
        else None
    )
    for name in ("order", "direction"):
        h, n, total = (out[name + "_" + k] for k in ("hits", "refs", "possible"))
        out[name + "_accuracy"] = rate(h, n)
        out[name + "_coverage"] = rate(n, total)
        out[name + "_recall"] = rate(h, total)
    return out
