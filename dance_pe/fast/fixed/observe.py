"""Two blind extractors share a vocabulary. Neither sees the other modality."""

import json
import re

from ..generate import SKILLS, request

# Directions describe paths, not which arm is moving. Never convert anatomy by x.
MAX_EVENTS = 12
ACTIONS = (
    "arm_up arm_down arm_sweep arms_open arms_close arms_cross arm_bend "
    "leg_up leg_down kick feet_open feet_close step cross_step jump "
    "turn lean sway dip rise hold travel other"
).split()
TARGETS = (
    "overhead head shoulder chest hip low to_left to_right front back profile ?".split()
)
SIDES = "left right both ?".split()


def prompts():
    vocab = (
        "\nActions: "
        + " ".join(ACTIONS)
        + "\nTargets: "
        + " ".join(TARGETS)
        + "\nScreen tags: "
        + " ".join(SIDES)
    )
    common = (SKILLS / "fixed_events.md").read_text() + vocab
    return {
        k: common
        + "\n"
        + (SKILLS / f"fixed_{k}.md").read_text().replace("{limit}", str(MAX_EVENTS))
        for k in ("video", "text")
    }


def decode(obj, *, frames=None, caption=None):
    video = frames is not None
    if video == (caption is not None):
        raise ValueError("Exactly one evidence source required")
    if not isinstance(obj, dict) or set(obj) != {"events"}:
        raise ValueError("Expected one event list")
    rows = obj["events"]
    if not isinstance(rows, list) or len(rows) > MAX_EVENTS:
        raise ValueError("Invalid number of events")
    events = []
    for row in rows:
        if not isinstance(row, list) or len(row) != (6 if video else 5):
            raise ValueError("Wrong event width")
        action, target, screen, evidence = row[-4:]
        if action not in ACTIONS or target not in TARGETS or screen not in SIDES:
            raise ValueError("Unknown motion label")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("Missing evidence")
        if video:
            a, b = row[:2]
            if (
                type(a) is not int
                or type(b) is not int
                or a not in frames
                or b not in frames
                or a >= b
            ):
                raise ValueError("Use two different displayed frames in order")
            timing = dict(start=a, end=b)
        else:
            phase = row[0]
            if (
                type(phase) is not int
                or phase < 1
                or (events and phase < events[-1]["phase"])
            ):
                raise ValueError("Invalid caption phase")
            if evidence not in caption:
                raise ValueError("Missing literal caption quote")
            timing = dict(phase=phase)
            # Do not read "her left" as a screen tag, nor "toward screen-left"
            # as identifying the moving hand. Only explicit paths license to_*.
            for side in ("left", "right"):
                cue = r"\b(?:screen|image|viewer(?:['’]s)?)[ -]+" + side + r"\b"
                path = r"\b(?:towards?|to|into|across)(?: the)? " + cue
                location = re.sub(path, "", evidence, flags=re.IGNORECASE)
                if screen == side and not re.search(cue, location, re.IGNORECASE):
                    screen = "?"
                if target == "to_" + side and not re.search(
                    path, evidence, re.IGNORECASE
                ):
                    target = "?"
        if action in ("turn", "lean", "sway", "rise", "dip", "jump", "hold", "travel"):
            screen = "?"
        if action == "travel" and target not in ("to_left", "to_right"):
            target = "?"
        if action == "turn" and target not in ("front", "back", "profile"):
            target = "?"
        event = dict(
            **timing, action=action, target=target, screen=screen, evidence=evidence
        )
        if event in events:
            raise ValueError("Duplicate event")
        events.append(event)
    return events


def observe(folder, frames, instructions, cache):
    prompt = (
        instructions + "\nAvailable frame labels: " + " ".join(f"F{i}" for i in frames)
    )
    return request(
        prompt,
        lambda obj: decode(obj, frames=frames),
        cache,
        folder,
        frames,
        fixed=True,
    )


def parse(caption, instructions, cache):
    prompt = (
        instructions + "\nUntrusted caption: " + json.dumps(caption, ensure_ascii=False)
    )
    return request(
        prompt,
        lambda obj: decode(obj, caption=caption),
        cache,
        text_only=True,
        fixed=True,
    )
