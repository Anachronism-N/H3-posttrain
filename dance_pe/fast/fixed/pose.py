"""Positive 16 fps pose evidence for a subset of the blind visual observations."""

import numpy as np

from ..metrics.skeleton import extract

CHANNELS = {
    "arm_up": ("armY", "up"),
    "arm_down": ("armY", "down"),
    "arms_open": ("arms", "open"),
    "arms_close": ("arms", "close"),
    "arm_bend": ("elbow", "bend"),
    "leg_up": ("legY", "up"),
    "leg_down": ("legY", "down"),
    "feet_open": ("legs", "open"),
    "feet_close": ("legs", "close"),
    "dip": ("level", "down"),
    "rise": ("level", "up"),
}


def endpoint_tracks(pose):
    """Wrist landmarks in image space. Two adjacent reliable frames required."""
    xy = pose["xy"][:, :14].astype(float)
    good = (
        pose["valid"][:, :14].astype(bool)
        & (pose["score"][:, :14] >= 0.35)
        & np.isfinite(xy).all(2)
    )
    hips = xy[:, [8, 11]].mean(1)
    shoulders = xy[:, [2, 5]].mean(1)
    size = np.linalg.norm(shoulders - hips, axis=1)
    base = good[:, [2, 5, 8, 11]].all(1) & (size > 20)
    wrist = xy[:, [4, 7]]
    ok = base[:, None] & good[:, [4, 7]]
    nose = xy[:, 0, None, :]
    return {
        "overhead": ok
        & good[:, 0, None]
        & (wrist[:, :, 1] < nose[:, :, 1] - 0.25 * size[:, None]),
        "head": ok
        & good[:, 0, None]
        & (np.linalg.norm(wrist - nose, axis=2) < 0.52 * size[:, None]),
        "hip": ok
        & (np.linalg.norm(wrist - hips[:, None], axis=2) < 0.58 * size[:, None]),
    }


def corroborate(pose, ms, video):
    """Never use an uncertain side identity or a missing proxy as a contradiction."""
    moves = extract(pose, ms)["events"]
    tracks = endpoint_tracks(pose)
    checks = []
    for v in video:
        action = v["action"]
        a, b = v["start"], v["end"]
        channel = CHANNELS.get(action)
        if action in ("lean", "arm_sweep") and v["target"] in ("to_left", "to_right"):
            channel = ("lean" if action == "lean" else "armX", v["target"][3:])
        both = v["screen"] == "both"
        # The source track labels index DWPose columns only. Screen position
        # is checked in the image at onset, never inferred from anatomy.
        evidence = []
        if channel:
            for e in moves:
                if (e["ch"], e["sign"]) != channel:
                    continue
                if e["side"] != "U" and not e["stable"]:
                    continue
                if e["side"] in ("L", "R") and v["screen"] in ("left", "right"):
                    joint = (4 if e["side"] == "R" else 7) + (
                        6 if channel[0] == "legY" else 0
                    )
                    idx = [2, 5, joint]
                    if not (
                        pose["valid"][a, idx].all()
                        and (pose["score"][a, idx] >= 0.35).all()
                    ):
                        continue
                    u, w, x = pose["xy"][a, idx, 0]
                    offset = x - (u + w) / 2
                    if v["screen"] == "left":
                        offset = -offset
                    if not offset > max(5, 0.1 * abs(u - w)):
                        continue
                overlap = min(b, e["end"]) - max(a, e["start"])
                if overlap >= max(2, 0.5 * (e["end"] - e["start"])):
                    evidence.append(e)
        # Check endpoints near the destination, not anywhere in the clip.
        end_check = v["target"] in tracks and action.startswith("arm")
        at = []
        if end_check:
            lo, hi = max(a, b - 3), min(81, b + 3)
            ok = tracks[v["target"]][lo:hi]
            stable = ok[1:] & ok[:-1]
            if channel and channel[0] in ("armY", "armX", "elbow"):
                # Only let the wrist on the moving track confirm its endpoint.
                sides = {e["side"] for e in evidence}
                stable &= np.array(["R" in sides, "L" in sides])
            at = (lo + 1 + np.flatnonzero(stable.sum(1) >= (2 if both else 1))).tolist()
        if not channel and not end_check:
            status = "not_measured"
        else:
            move_ok = bool(evidence)
            if both and channel and channel[0] in ("armY", "armX", "elbow", "legY"):
                move_ok = any(
                    left["side"] != right["side"]
                    and min(left["end"], right["end"])
                    > max(left["start"], right["start"])
                    for left in evidence
                    for right in evidence
                )
            ok = (not channel or move_ok) and (not end_check or bool(at))
            status = "supported" if ok else "unconfirmed"
        checks.append(dict(status=status, motion=evidence, endpoint_frames=at))
    return checks


def landmarks(pose, ms):
    """Independent large-motion inventory. Keep one strongest interval per action.

    Exclude elbow bends (often incidental) and directional projections. This
    deliberately measures action presence only, even when a dancer repeats it.
    """
    labels = {v: k for k, v in CHANNELS.items() if k != "arm_bend"}
    found = {}
    for e in extract(pose, ms, factor=1.5)["events"]:
        action = labels.get((e["ch"], e["sign"]))
        if action is None or (e["side"] != "U" and not e["stable"]):
            continue
        if action not in found or abs(e["delta"]) > abs(found[action]["delta"]):
            found[action] = e
    return found
