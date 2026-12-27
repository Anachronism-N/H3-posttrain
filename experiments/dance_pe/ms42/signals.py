"""Original eight 2D channels and source events from ms_pose2d_draft.py.
Source revision 5b66ce02c140de45f01a24d0f26ffbc77135c1af in H3-posttrain.
"""
import numpy as np
from scripts_omnidance.exp.ms.dwpose_full_extract import joint_layout

RULES = {"min_frames": 3, "min_duration_s": 0.15,
         "wrist_min_delta_body_scales": 0.20, "wrist_min_speed_body_scales_s": 0.15,
         "angle_min_delta_degrees": 20.0, "angle_min_speed_degrees_s": 15.0,
         "max_gap_s": 0.5, "gap_median_multiplier": 3.0}


def rule_signals(data, mask):
    names = joint_layout()["names"]
    index = {name: i for i, name in enumerate(names)}
    xy, n = data["xy"].astype(float), len(data["times"])
    torso = [index[k] for k in ("right_shoulder", "left_shoulder", "right_hip", "left_hip")]
    r, l, rh, lh = torso
    width = np.linalg.norm(xy[:, r] - xy[:, l], axis=1)
    length = np.linalg.norm((xy[:, r] + xy[:, l] - xy[:, rh] - xy[:, lh]) / 2, axis=1)
    scale = (width + length) / 2
    body_ok = mask[:, torso].all(axis=1) & np.isfinite(scale) & (width >= 1) & (length >= 1)
    ratio = np.full(n, np.nan)
    np.divide(width, length, out=ratio, where=length >= 1)
    body_ok &= (ratio >= 0.1) & (ratio <= 5)
    signals = []
    for side, label in (("right", "一侧"), ("left", "另一侧")):
        shoulder, elbow, wrist, hip, knee, ankle = [index[f"{side}_{part}"] for part in
                                                  ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")]
        arm_ok = body_ok & mask[:, [shoulder, wrist]].all(axis=1)
        for axis, axis_label in ((0, "horizontal"), (1, "vertical")):
            values = np.full(n, np.nan)
            values[arm_ok] = (xy[arm_ok, wrist, axis] - xy[arm_ok, shoulder, axis]) / scale[arm_ok]
            signals.append({"name": f"{side}_wrist_relative_shoulder_{axis_label}", "values": values,
                            "valid": arm_ok, "joints": torso + [wrist], "label": label,
                            "kind": axis_label, "unit": "body_scale"})
        for kind, joints in (("elbow", [shoulder, elbow, wrist]), ("knee", [hip, knee, ankle])):
            a, b, c = joints
            u, v = xy[:, a] - xy[:, b], xy[:, c] - xy[:, b]
            ul, vl = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
            ok = body_ok & mask[:, joints].all(axis=1) & (ul >= 1) & (vl >= 1)
            values = np.full(n, np.nan)
            cosine = np.sum(u[ok] * v[ok], axis=1) / (ul[ok] * vl[ok])
            values[ok] = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            signals.append({"name": f"{side}_{kind}_projected_angle", "values": values,
                            "valid": ok, "joints": sorted(set(torso + joints)), "label": label,
                            "kind": kind, "unit": "degrees"})
    return signals, body_ok


def contiguous_spans(ok, links):
    spans, start = [], None
    for i, present in enumerate(ok):
        if present:
            if start is None:
                start = i
            elif not links[i - 1]:
                spans.append((start, i - 1))
                start = i
        elif start is not None:
            spans.append((start, i - 1))
            start = None
    if start is not None:
        spans.append((start, len(ok) - 1))
    return spans


def extract_events(data, signals, links):
    times, indices, events = data["times"], data["frame_indices"], []
    for signal in signals:
        values, ok = signal["values"], signal["valid"]
        angle = signal["unit"] == "degrees"
        min_speed = RULES["angle_min_speed_degrees_s" if angle else "wrist_min_speed_body_scales_s"]
        min_delta = RULES["angle_min_delta_degrees" if angle else "wrist_min_delta_body_scales"]
        for lo, hi in contiguous_spans(ok, links):
            if hi - lo < 2:
                continue
            speed = np.diff(values[lo:hi + 1]) / np.diff(times[lo:hi + 1])
            directions = np.where(speed > min_speed, 1, np.where(speed < -min_speed, -1, 0))
            edge = 0
            while edge < len(directions):
                end = edge + 1
                direction = int(directions[edge])
                while end < len(directions) and directions[end] == direction:
                    end += 1
                a, b = lo + edge, lo + end
                delta, duration = float(values[b] - values[a]), float(times[b] - times[a])
                if direction and b - a + 1 >= RULES["min_frames"] and duration >= RULES["min_duration_s"] and abs(delta) + 1e-9 >= min_delta:
                    kind, label = signal["kind"], signal["label"]
                    if kind == "vertical":
                        action = "上移" if direction < 0 else "下移"
                        text = f"{label}手腕相对肩部在画面中{action}。"
                    elif kind == "horizontal":
                        action = "向画面右侧移动" if direction > 0 else "向画面左侧移动"
                        text = f"{label}手腕相对肩部{action}。"
                    else:
                        action = "增大" if direction > 0 else "减小"
                        joint_label = "肘" if kind == "elbow" else "膝"
                        text = f"{label}{joint_label}部的二维投影夹角{action}。"
                    events.append({"start": float(times[a]), "end": float(times[b]),
                                   "kind": kind, "direction": direction, "text": text,
                                   "support": {"signal": signal["name"], "unit": signal["unit"],
                                               "joint_indices": signal["joints"], "frame_indices": indices[a:b + 1].tolist(),
                                               "times": times[a:b + 1].tolist(), "values": values[a:b + 1].tolist(),
                                               "dt_seconds": np.diff(times[a:b + 1]).tolist(),
                                               "delta": delta, "mean_speed_per_s": delta / duration}})
                edge = end
    events.sort(key=lambda e: (e["start"], e["end"], e["support"]["signal"]))
    for i, event in enumerate(events):
        event["event_id"] = f"e{i:04d}"
    return events
