"""Find precise finger claims in intervals with explicit hand uncertainty.

An editorial cue may be better supported than the initial observations. Matching
a caveat is a reason to look at the pixels again, never a factual verdict.
"""

import re

MODIFIER = r"(?:separated|extended|raised|splayed|visible|outstretched|upright|spread)"
CLAIM = re.compile(
    r"\b(?:thumbs?|pink(?:y|ies)|(?:index|middle|ring|little|first|one|two|three|four|five)"
    r"(?:\s+and\s+(?:index|middle|ring|little))?"
    rf"(?:[- ]{MODIFIER}){{0,2}}[- ]finger(?:tip)?s?)\b",
    re.IGNORECASE,
)
HAND = re.compile(
    r"\b(?:hands?|fingers?|fingertips?|digits?|thumbs?|knuckles?|palms?)\b",
    re.IGNORECASE,
)
UNCERTAIN = re.compile(
    r"\b(?:blur\w*|indistinct|hidden|obscur\w*|unclear|unreadable|uncertain|occlud\w*|"
    r"cropp\w*|cut off|out of (?:the )?(?:picture|frame|view)|outside|hard to|difficult to|"
    r"cannot|can't|not (?:clearly|visible|clear|discernible|legible|readable|distinguishable|resolv\w*))\b",
    re.IGNORECASE,
)
SIDE = re.compile(r"\bscreen-(left|right)\b", re.IGNORECASE)


def pieces(text):
    return [v.strip() for v in re.split(r"(?<=[.!?])\s+|[;\n]", text) if v.strip()]


def opposite(text, other):
    a = set(SIDE.findall(text.lower()))
    b = set(SIDE.findall(other.lower()))
    return len(a) == len(b) == 1 and a != b


def key(value):
    text = re.sub(rf"\b{MODIFIER}\b", "", value.lower())
    return re.sub(r"[- ]+", " ", text).removesuffix("s")


def check(event, watch):
    """Look for named or counted fingers where the observers reported limited visibility."""
    result = []
    a, b = event["f"]
    claims = [(line, list(CLAIM.finditer(line))) for line in pieces(event["text"])]
    if not any(matches for _, matches in claims):
        return []
    overlap = [
        (j, watch[j])
        for j in event["blind"]
        if watch[j]["f"][0] <= b and watch[j]["f"][1] >= a
    ]
    notes = [("watch", j, v["uncertain"]) for j, v in overlap]
    notes.append(("review", None, event["uncertainty"]))
    for line, matches in claims:
        if not matches:
            continue
        evidence = []
        for stage, j, note in notes:
            for part in pieces(note):
                if (
                    not HAND.search(part)
                    or not UNCERTAIN.search(part)
                    or opposite(line, part)
                ):
                    continue
                evidence.append({"stage": stage, "watch_index": j, "note": part})
        if not evidence:
            continue
        prior = {
            key(m[0])
            for _, v in overlap
            for clause in pieces(v["text"])
            if not opposite(line, clause)
            for m in CLAIM.finditer(clause)
        }
        for match in matches:
            result.append(
                {
                    "phrase": match[0],
                    "sentence": line,
                    "also_named_in_watch": key(match[0]) in prior,
                    "caveats": evidence,
                }
            )
    return result
