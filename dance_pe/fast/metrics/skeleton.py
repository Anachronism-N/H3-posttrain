"""Extract large excursions of torso-normalized joint signals on valid runs."""

import itertools

import numpy as np


def extremes(y, threshold):
    # Reversals must exceed the same hysteresis as a new excursion.
    lo = hi = 0
    trend = 0
    out = []
    for i, a in enumerate(y):
        if a > y[hi]:
            hi = i
        if a < y[lo]:
            lo = i
        if trend >= 0 and y[hi] - a >= threshold:
            out.append(hi)
            trend = -1
            lo = i
        elif trend <= 0 and a - y[lo] >= threshold:
            out.append(lo)
            trend = 1
            hi = i
    if trend:
        out.append(hi if trend == 1 else lo)
    return list(itertools.pairwise(out))


def extract(p, ms, factor=1):
    if not 0 < factor < 10:
        raise ValueError("Invalid threshold multiplier")
    x = p["xy"][:, :14].astype(float)
    valid = (
        p["valid"][:, :14].astype(bool)
        & (p["score"][:, :14] >= 0.35)
        & np.isfinite(x).all(-1)
    )

    def good(j):
        return valid[:, j].all(1)

    neck = (x[:, 2] + x[:, 5]) / 2
    hip = (x[:, 8] + x[:, 11]) / 2
    scales = np.linalg.norm(neck - hip, axis=1)[good([2, 5, 8, 11])]
    size = (
        np.median(scales)
        if len(scales) >= 10
        else 1.35 * np.median(np.linalg.norm(x[:, 2] - x[:, 5], axis=1)[good([2, 5])])
    )
    if not np.isfinite(size) or size <= 0:
        raise ValueError("Missing torso scale")
    x /= size
    neck /= size
    hip /= size
    ref = []
    coverage = {}
    risk = {}
    for e in ms["events"]:
        a = ms["source_meta"][e["event_id"]]
        if "track_uncertain" in a.get("flags", []):
            r = risk.setdefault(
                e["support"]["signal"].split("_")[0][0].upper(), np.zeros(81, bool)
            )
            r[a["first"] : a["last"] + 1] = True

    def add(ch, side, v, joints, names, threshold):
        ok = good(joints) & np.isfinite(v)
        jumps = (np.linalg.norm(np.diff(x[:, joints], axis=0), axis=2) > 0.72).any(1)
        ok[1:] &= ~jumps
        coverage[ch + side] = round(float(ok.mean()), 3)
        edges = np.flatnonzero(np.diff(np.r_[0, ok, 0]))
        for start, end in edges.reshape(-1, 2):
            if end - start < 5:
                continue
            smooth = np.convolve(
                np.pad(v[start:end], 2, mode="edge"),
                np.array([1, 2, 3, 2, 1]) / 9,
                mode="valid",
            )
            for first, h in extremes(smooth, threshold * factor):
                if h - first < 3:
                    continue
                delta = smooth[h] - smooth[first]
                a = int(start + first)
                b = int(start + h)
                identity = side != "U" and (
                    side not in risk or not risk[side][a : b + 1].any()
                )
                ref.append(
                    {
                        "ch": ch,
                        "side": side,
                        "sign": names[int(delta > 0)],
                        "start": a,
                        "end": b,
                        "delta": round(float(delta), 3),
                        "stable": identity,
                    }
                )

    for side, arm, leg in [("R", 2, 8), ("L", 5, 11)]:
        for base, name in [(arm, "elbow"), (leg, "knee")]:
            i, j, k = base, base + 1, base + 2
            a, b = x[:, i] - x[:, j], x[:, k] - x[:, j]
            norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            ang = np.degrees(
                np.arccos(np.clip((a * b).sum(1) / np.maximum(norm, 1e-8), -1, 1))
            )
            ang[norm < 0.035] = np.nan
            add(name, side, ang, [i, j, k], ["bend", "extend"], 45)
        add(
            "armY",
            side,
            x[:, arm + 2, 1] - x[:, arm, 1],
            [arm, arm + 2],
            ["up", "down"],
            0.58,
        )
        add(
            "armX",
            side,
            x[:, arm + 2, 0] - x[:, arm, 0],
            [arm, arm + 2],
            ["left", "right"],
            0.67,
        )
        add(
            "legY",
            side,
            x[:, leg + 2, 1] - x[:, leg, 1],
            [leg, leg + 2],
            ["up", "down"],
            0.40,
        )
    for ch, i, j in [("arms", 4, 7), ("legs", 10, 13)]:
        add(
            ch,
            "U",
            np.abs(x[:, i, 0] - x[:, j, 0]),
            [i, j],
            ["close", "open"],
            0.75 if i == 4 else 0.47,
        )
    add("lean", "U", neck[:, 0] - hip[:, 0], [2, 5, 8, 11], ["left", "right"], 0.46)
    add(
        "level",
        "U",
        hip[:, 1] - np.maximum(x[:, 10, 1], x[:, 13, 1]),
        [8, 11, 10, 13],
        ["up", "down"],
        0.35,
    )
    return {
        "events": sorted(ref, key=lambda e: e["start"] + e["end"]),
        "visibility": coverage,
    }
