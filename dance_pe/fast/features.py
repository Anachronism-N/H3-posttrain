"""Rank motion extrema, tracking risks and RGB changes. Budget MS4.2 hints."""

import json

import numpy as np


def uncertain(e):
    return bool(e["flags"]) or (e["score"] is not None and e["score"] < 0.3)


def features(p, raw, rows):
    x = p["xy"][:, :14].astype(float)
    ok = (
        (p["score"][:, :14] >= 0.3)
        & np.isfinite(x).all(2)
        & p["valid"][:, :14].astype(bool)
    )
    size = max(
        20, np.nanmedian(np.linalg.norm(x[:, 1] - (x[:, 8] + x[:, 11]) / 2, axis=1))
    )
    x = np.nan_to_num(x / size)
    y = np.pad(x, ((1, 1), (0, 0), (0, 0)), mode="edge")
    y = (y[:-2] + 2 * y[1:-1] + y[2:]) / 4
    risk = np.zeros(81)
    motion = np.zeros(81)
    signals = {}
    for a, b, c in [(2, 3, 4), (5, 6, 7), (8, 9, 10), (11, 12, 13)]:
        good = ok[:, [a, b, c]].all(1)
        u = y[:, c] - y[:, a]
        v, w = y[:, a] - y[:, b], y[:, c] - y[:, b]
        angle = np.arccos(
            np.clip(
                (v * w).sum(1)
                / (np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1) + 1e-7),
                -1,
                1,
            )
        )
        z = np.column_stack((u, angle * 0.45))
        signals[c] = (z, good)
        jump = np.r_[0, np.linalg.norm(np.diff(x[:, c], axis=0), axis=1) > 0.8]
        risk += (
            ~good
            + 2 * jump
            + 2 * np.abs(np.diff(good.astype(int), prepend=int(good[0])))
        )
        for i in range(2, 79):
            if i % 4 == 0 or not good[i - 2 : i + 3].all():
                continue
            left = i // 4 * 4
            r = left + 4
            if not good[[left, r]].all():
                continue
            delta = np.linalg.norm(z[i] - ((r - i) * z[left] + (i - left) * z[r]) / 4)
            reversal = max(0, -np.dot(z[i] - z[i - 2], z[i + 2] - z[i])) ** 0.5
            motion[i] = max(motion[i], delta + reversal)
    for e in raw:
        if uncertain(e):
            first, r = e["f"]
            risk[first : r + 1] += 0.4
            risk[[first, r]] += 1
    extra = {}

    def add(order, n, label, sep):
        for i in order:
            if not i % 4 or any(abs(i - j) < sep for j in extra):
                continue
            extra[int(i)] = label
            n -= 1
            if not n:
                break

    add([i for i in np.argsort(-motion) if motion[i] > 0.055], 8, "pose", 3)
    add([i for i in np.argsort(-risk) if risk[i] > 0], 4, "risk", 3)
    for name in ["change", "residual"]:
        add([r["frame"] for r in sorted(rows, key=lambda r: -r[name])], 2, name, 2)
    groups = {}
    for e in raw:
        t = e["text"]
        first, r = e["f"]
        weak = uncertain(e)
        if weak:
            part = next(
                (
                    s
                    for s in [
                        "wrist",
                        "elbow",
                        "arm",
                        "knee",
                        "ankle",
                        "hip",
                        "hand",
                        "shoulder",
                    ]
                    if s in t
                ),
                "body",
            )
            t = "Check " + part + " motion (uncertain)"
        g = groups.setdefault(t, [])
        if g and first <= g[-1][1] + 2 and not weak:
            start = g[-1][0]
            c = (7 if "left " in t else 4) + (6 if "knee" in t else 0)
            z, good = signals[c]
            z = z[start : r + 1]
            if (
                good[start : r + 1].all()
                and ("left " in t or "right " in t)
                and np.linalg.norm(np.diff(z, axis=0), axis=1).sum()
                < 1.35 * np.linalg.norm(z[-1] - z[0]) + 0.15
            ):
                g[-1][1] = max(g[-1][1], r)
                continue
        if weak and g and first <= g[-1][1] + 1:
            g[-1][1] = max(g[-1][1], r)
            continue
        g.append([first, r, t])
    pool = [h for g in groups.values() for h in g]
    hints = []
    counts = np.zeros(6)
    while pool:

        def value(h):
            first, r, t = h
            return (
                1
                + min(12, r - first) / 12
                + 0.4 * ("angle" not in t)
                - 0.45 * t.startswith("Check")
            ) / (1 + counts[first // 14])

        h = max(pool, key=value)
        pool.remove(h)
        if len(json.dumps(hints + [h])) > 2350:
            break
        hints.append(h)
        counts[h[0] // 14] += 1
    return extra, sorted(hints)
