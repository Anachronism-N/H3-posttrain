"""One-to-one matching, with ambiguity masks for diagnostic attributes."""

import collections
import itertools
import re


def normalize(q):
    return re.sub("[^a-z0-9]+", " ", q.lower()).strip()


def ratio(a, b):
    return round(a / b, 5) if b else None


def evaluate(doc, ref):
    refrows = ref["events"]
    vis = ref["visibility"]
    c = collections.Counter()
    text = []
    skip = []
    order = []
    direction = []
    limb = []
    repeats = []
    for ph, ch, side, sign, count, q in doc["events"]:
        c["parsed"] += 1
        if not normalize(q) or normalize(q) not in normalize(doc["caption"]):
            skip.append(("quote", q))
            c["badquote"] += 1
            continue
        if ch == "armX" and not re.search(
            r"\b(?:arms?|hands?|wrists?|elbows?|forearms?)\b", q.lower()
        ):
            skip.append(("no_arm_in_quote", q))
            continue
        if ch in ("armX", "lean") and not re.search(
            r"\b(?:screen|viewer(?:.s)?|image|frame)\W+(?:s )?" + sign + r"\b",
            q.lower(),
        ):
            skip.append(("ambiguous_direction", q))
            continue
        if ch == "other" or count == 0:
            skip.append(("unsupported", q))
            continue
        specific = ch in ("armY", "armX", "legY", "elbow", "knee")
        if not specific:
            side = "U"
        sides = list("LR") if specific and side in ("U", "B") else [side]
        if not all(vis.get(ch + t, 0) >= 0.60 for t in sides):
            skip.append(("visibility", q))
            continue
        c["usable"] += 1
        if count > 1:
            repeats.append(
                int(
                    sum(
                        r["ch"] == ch and r["sign"] == sign and r["side"] in sides
                        for r in refrows
                    )
                    == count * (2 if side == "B" else 1)
                )
            )
        for z in range(count):
            for t in sides if side == "B" else [side]:
                text.append(
                    {
                        "ph": ph,
                        "ch": ch,
                        "side": t,
                        "sign": sign,
                        "quote": q,
                        "explicit": side in ["L", "R"],
                    }
                )

    def possible(t, attr=None):
        return [
            i
            for i, r in enumerate(refrows)
            if r["ch"] == t["ch"]
            and (attr == "sign" or r["sign"] == t["sign"])
            and (attr == "side" or t["side"] == "U" or r["side"] == t["side"])
        ]

    # Match within the same channel, sign and (if given) side, once per occurrence.
    candidates = [possible(t) for t in text]
    pairs = {}

    def take(i, seen):
        for j in candidates[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in pairs or take(pairs[j], seen):
                pairs[j] = i
                return True
        return False

    for i in sorted(range(len(text)), key=lambda i: len(candidates[i])):
        take(i, set())
    unique = []
    for j, i in pairs.items():
        if len(candidates[i]) == 1 and sum(j in a for a in candidates) == 1:
            unique.append((text[i], refrows[j]))
    for (t, r), (u, v) in itertools.combinations(unique, 2):
        if t["ph"] == u["ph"] or not (r["end"] < v["start"] or v["end"] < r["start"]):
            continue
        order.append(int((t["ph"] < u["ph"]) == (r["end"] < v["start"])))
    for t in text:
        # Leave out the attribute being evaluated. Skip ambiguous alternatives.
        if t["ch"] in ["armY", "armX", "legY", "lean", "level", "arms", "legs"]:
            opts = {refrows[i]["sign"] for i in possible(t, "sign")}
            if len(opts) == 1:
                direction.append(int(t["sign"] in opts))
        if t["explicit"]:
            c["explicit"] += 1
            opts = possible(t, "side")
            if (
                opts
                and all(refrows[i]["stable"] for i in opts)
                and len({refrows[i]["side"] for i in opts}) == 1
            ):
                limb.append(int(t["side"] == refrows[opts[0]]["side"]))
    c.update(matches=len(pairs), claims=len(text), refs=len(refrows))
    for k, v in {
        "order": order,
        "direction": direction,
        "limb": limb,
        "repeat": repeats,
    }.items():
        c[k] = sum(v)
        c[k + "_n"] = len(v)
    return {"counts": dict(c), "excluded": skip, "claims": text, "pairs": pairs}


def metrics(c):
    c = collections.Counter(c)
    m = c["matches"]
    return dict(
        coverage=ratio(c["usable"], c["parsed"]),
        precision=ratio(m, c["claims"]),
        recall=ratio(m, c["refs"]),
        f1=ratio(2 * m, c["claims"] + c["refs"]),
        **{
            k: ratio(c[k], c[k + "_n"])
            for k in ["direction", "limb", "order", "repeat"]
        },
    )
