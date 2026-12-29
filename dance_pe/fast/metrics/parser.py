"""Parse caption text in isolation. Keep unsupported events for coverage counts."""

from ..generate import SKILLS, request

ALLOWED = {
    "armY": "up down",
    "armX": "left right",
    "arms": "open close",
    "elbow": "bend extend",
    "legY": "up down",
    "legs": "open close",
    "knee": "bend extend",
    "level": "up down",
    "lean": "left right",
    "other": "na",
}


def normalized(result):
    events = result["events"]
    if not isinstance(events, list) or not 1 <= len(events) <= 18:
        raise ValueError("Expected 1 to 18 events")
    rows = []
    for ph, ch, side, sign, count, q in events:
        if ch not in ALLOWED or sign not in ALLOWED[ch].split():
            ch, side, sign = "other", "U", "na"
        if side not in ("L", "R", "U", "B"):
            side = "U"
        if (
            type(ph) != int
            or ph < 1
            or type(count) != int
            or not 0 <= count <= 20
            or not isinstance(q, str)
            or not q.strip()
        ):
            raise ValueError("Invalid phase, count or quote")
        rows.append([ph, ch, side, sign, count, q])
    return rows


def parse(caption, cache):
    prompt = (SKILLS / "parser.md").read_text().rstrip() + "\nCaption:\n" + caption
    receipt = request(prompt, normalized, cache, text_only=True)
    return {"caption": caption, "events": normalized(receipt["result"])}
