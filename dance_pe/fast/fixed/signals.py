"""DWPose review windows. These projections never create a claim or a score."""

import numpy as np


def excursion(values, usable, frames, minimum):
    """Largest stable change in 0.25–1.5 s. Never interpolate through a track gap."""
    y = np.asarray(values, dtype=float)
    good = usable & np.isfinite(y)
    best = None
    for start, stop in np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(
        -1, 2
    ):
        if stop - start < 5:
            continue
        idx = np.array([i for i in frames if start <= i < stop], dtype=int)
        if len(idx) < 2:
            continue
        med = np.median(
            np.lib.stride_tricks.sliding_window_view(
                np.pad(y[start:stop], 1, mode="edge"), 3
            ),
            axis=1,
        )[idx - start]
        dt = idx[None, :] - idx[:, None]
        diff = med[None, :] - med[:, None]
        strength = np.where((dt >= 4) & (dt <= 24), abs(diff), 0)
        i, j = np.unravel_index(strength.argmax(), strength.shape)
        if strength[i, j] >= minimum and (
            best is None or strength[i, j] > abs(best["delta"])
        ):
            best = dict(
                start=int(idx[i]), end=int(idx[j]), delta=round(float(diff[i, j]), 3)
            )
    return best


def cues(pose, frames):
    """Return high-amplitude windows and hand crops in original pixel coordinates.

    A changing hand projection may be foreshortening. Hip motion may be camera
    motion. Ankle-relative displacement says nothing about forces or contact.
    """
    xy = pose["xy"].astype(float)
    valid = (
        pose["valid"].astype(bool) & (pose["score"] >= 0.45) & np.isfinite(xy).all(-1)
    )
    hip = xy[:, [8, 11]].mean(1)
    shoulders = xy[:, [2, 5]].mean(1)
    length = np.linalg.norm(shoulders - hip, axis=1)
    good = valid[:, [2, 5, 8, 11]].all(1) & (length > 20)
    if good.sum() < 10:
        return {}
    scale = float(np.median(length[good]))
    good &= (length > 0.55 * scale) & (length < 1.6 * scale)
    good[1:] &= np.linalg.norm(np.diff(hip, axis=0), axis=1) < 0.4 * scale
    feet = xy[:, [10, 13]]
    middle = feet.mean(1)
    solid = good & valid[:, [10, 13]].all(1)
    solid[1:] &= np.linalg.norm(np.diff(middle, axis=0), axis=1) < 0.45 * scale
    out = {
        "travel": excursion(hip[:, 0] / scale, good, frames, 0.65),
        "support": excursion((hip[:, 0] - middle[:, 0]) / scale, solid, frames, 0.32),
    }
    # DWPose 134: 21 points per hand. Require four MCPs, four tips, both
    # wrist estimates and enough native image resolution for a useful crop.
    for start, wrist in ((92, 7), (113, 4)):
        if xy.shape[1] < start + 21:
            continue
        base = start + np.array([5, 9, 13, 17])
        tips = base + 3
        root = xy[:, start]
        palm = np.linalg.norm(xy[:, base] - root[:, None], axis=2).mean(1)
        reach = np.linalg.norm(xy[:, tips] - root[:, None], axis=2).mean(1)
        ok = good & valid[:, np.r_[wrist, start, base, tips]].all(1)
        ok &= (palm >= 12) & (palm < 0.38 * scale)
        ok &= np.linalg.norm(root - xy[:, wrist], axis=1) < 0.22 * scale
        ok[1:] &= np.linalg.norm(np.diff(root, axis=0), axis=1) < 0.65 * scale
        event = excursion(reach / np.maximum(palm, 1), ok, frames, 0.42)
        if event and abs(event["delta"]) > abs(
            (out.get("hands") or {}).get("delta", 0)
        ):
            out["hands"] = event
        choices = [f for f in frames if ok[f]]
        if not choices:
            continue
        # Also show a stationary, clearly visible hand. No gesture is inferred.
        points = (
            [event["start"], event["end"]]
            if event
            else [max(choices, key=lambda f: palm[f])]
        )
        for f in points:
            center = xy[f, base].mean(0)
            if not (0 <= center[0] < 704 and 0 <= center[1] < 1280 and palm[f] < 150):
                continue
            out.setdefault("crops", []).append(
                [f, round(center[0]), round(center[1]), round(2.5 * palm[f])]
            )
    return {k: v for k, v in out.items() if v}
