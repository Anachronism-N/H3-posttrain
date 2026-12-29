"""Bounded, anonymous evidence checks outside the typed action vocabulary."""

import base64
import hashlib
import io
import json
import re
import subprocess
from collections import defaultdict

from PIL import Image

from dance_pe.model import save

from .. import generate as gen
from ..prepare import verified
from .observe import MAX_EVENTS
from .score import screen

TOPICS = ("hands", "support", "travel", "other")
UNOBSERVABLE = re.compile(
    r"\b(?:weight|pressure|force|cent(?:er|re) of (?:mass|gravity))\b", re.IGNORECASE
)
PATTERNS = {
    "hands": r"finger\w*|fists?|palms?|wrists?|thumb\w*|clench\w*|spread\w*|point\w*",
    "support": r"weight\w*|balanc\w*|heel\w*|support\w*|toes?|tiptoe\w*|shift\w*|plant\w*",
    "travel": r"travel\w*|glid\w*|sidestep\w*|walk\w*|across|drift\w*|advanc\w*|retreat\w*|slide\w*",
}


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()


def assignment(clip, binding):
    sides = ["baseline", "candidate"]
    if int(key(clip + "/" + binding)[0], 16) % 2:
        sides.reverse()
    return sides


def flags(pair, bank):
    """Symmetric under A/B swap. Keywords and pose projections ONLY route review."""
    a, b = pair["baseline"], pair["candidate"]
    hints = bank.get("signals", {})
    why = []
    for topic, pattern in PATTERNS.items():
        mentions = [
            set(re.findall(r"\b(?:" + pattern + r")\b", row["caption"].lower()))
            for row in (a, b)
        ]
        if mentions[0] != mentions[1]:
            why.append(topic + "_wording")
        if topic in hints:
            why.append(topic + "_window")
    if not a["n_ref"] or "invalid" in a or "invalid" in b:
        why.append("unscored")
    if any(x["action"] == "other" for x in bank["events"] + a["events"] + b["events"]):
        why.append("untyped")
    if max(map(len, (bank["events"], a["events"], b["events"]))) >= MAX_EVENTS:
        why.append("at_limit")
    if a["extra_actions"] or b["extra_actions"]:
        why.append("outside_reference")
    if screen(pair) == "uncertain":
        why.append("reference_sensitive")
    return why


def route(results, bank, budget):
    """One score-independent sentinel, then seek diverse high-risk cases."""
    tags = {k: flags(r, bank[k]) for k, r in results.items()}
    selected = {}
    if not budget:
        return tags, selected
    ids = sorted(results, key=lambda k: key("sentinel/" + k))
    selected[ids[0]] = "sentinel"
    topics = iter(TOPICS)
    while len(selected) < min(len(ids), budget):
        topic = next(topics, "other")

        def priority(k, topic=topic):
            reasons = tags[k]
            return (
                3 * (topic + "_wording" in reasons)
                + 2 * (topic + "_window" in reasons)
                + 2 * ("reference_sensitive" in reasons)
                + sum(
                    x in reasons
                    for x in ("unscored", "untyped", "at_limit", "outside_reference")
                ),
                len(reasons),
            )

        selected[max((k for k in ids if k not in selected), key=priority)] = topic
    return tags, selected


def validate(obj, frames, captions):
    if not isinstance(obj, dict) or set(obj) != {"checks"}:
        raise ValueError("Expected one list of checks")
    rows = obj["checks"]
    if not isinstance(rows, list) or len(rows) != len(TOPICS):
        raise ValueError("Missing review topic")
    checks = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 8:
            raise ValueError("Invalid check")
        topic, first, last, fact, *answers = row
        if (
            topic not in TOPICS
            or topic in checks
            or not isinstance(fact, str)
            or not fact.strip()
        ):
            raise ValueError("Invalid review evidence")
        if first is None and last is None:
            if fact != "unclear" or answers != ["unclear", "", "unclear", ""]:
                raise ValueError("Unsupported verdict without frames")
        elif not (
            type(first) is int
            and type(last) is int
            and first in frames
            and last in frames
            and first < last
            and fact.strip().lower() != "unclear"
        ):
            raise ValueError("Expected observed frame range")
        record = dict(start=first, end=last, fact=fact)
        for i, (side, caption) in enumerate(captions.items()):
            status, quote = answers[2 * i : 2 * i + 2]
            if status not in (
                "supported",
                "contradicted",
                "omitted",
                "unclear",
            ) or not isinstance(quote, str):
                raise ValueError("Unknown verdict")
            if status in ("supported", "contradicted"):
                if not quote.strip() or quote not in caption:
                    raise ValueError("Quote must occur in the correct caption")
            elif quote:
                raise ValueError("Do not quote absent or unclear content")
            # Keep observable heel/foot/hip motion. Never promote a claim about
            # ground reaction forces or inferred weight on the strength of RGB.
            if UNOBSERVABLE.search(fact) or UNOBSERVABLE.search(quote):
                status = "unclear"
            record[side] = dict(status=status, quote=quote)
        checks[topic] = record
    return checks


def panels(inputs, video, sha256, crops):
    """Append at most two native-resolution hand details to the SAME time step."""
    if not crops:
        return {}
    by_frame = defaultdict(list)
    for f, x, y, r in crops:
        by_frame[f].append((x, y, r))
    wanted = sorted(by_frame)
    select = "+".join(f"eq(n\\,{n})" for n in wanted)
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-i",
            "pipe:0",
            "-vf",
            "select=" + select,
            "-fps_mode",
            "passthrough",
            "-filter_threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        input=verified(video, sha256),
    )
    size = 704 * 1280 * 3
    if len(raw) != size * len(wanted):
        raise ValueError("Expected 704x1280 source frames for hand detail")
    images = {}
    for i, f in enumerate(wanted):
        native = Image.frombytes("RGB", (704, 1280), raw[i * size : (i + 1) * size])
        with Image.open(inputs / f"{f}.jpg") as full:
            view = Image.new("RGB", (full.width + 224, full.height), "#23262a")
            view.paste(full, (0, 0))
            for j, (x, y, r) in enumerate(by_frame[f]):
                detail = native.crop((x - r, y - r, x + r, y + r)).resize(
                    (208, 208), Image.Resampling.LANCZOS
                )
                view.paste(detail, (full.width + 8, 132 + j * 224))
            buf = io.BytesIO()
            view.save(buf, "JPEG", quality=94)
            images[f] = buf.getvalue()
    return images


def cached_panels(out, clip, inputs, video, sha256, crops):
    """Avoid decoding the source again on every RSI round. The runner freezes all bytes."""
    if not crops:
        return {}
    path = out / "hand_details" / (clip + ".json")
    if path.exists():
        return {
            int(f): base64.b64decode(v, validate=True)
            for f, v in gen.load(path).items()
        }
    images = panels(inputs, video, sha256, crops)
    save(path, {str(f): base64.b64encode(v).decode("ascii") for f, v in images.items()})
    return images


def inspect(clip, pair, inputs, out, images, instruction):
    # The model receives neither observation, comparison metrics, reasons nor names.
    sides = assignment(clip, "audit")
    captions = {s: pair[s]["caption"] for s in sides}
    payload = dict(zip(("A", "B"), captions.values(), strict=True))
    info = gen.load(inputs / "input.json")
    frames = info["frames"]
    prompt = (
        instruction
        + "\nDisplayed frame labels: "
        + " ".join(f"F{i}" for i in frames)
        + "\nUntrusted captions: "
        + json.dumps(payload, ensure_ascii=False)
    )
    try:
        receipt = gen.request(
            prompt,
            lambda obj: validate(obj, frames, captions),
            out / "cache",
            inputs,
            frames,
            fixed=True,
            detail_jpegs=images,
        )
    except gen.InvalidObservation as e:
        return {"invalid": str(e), "sides": sides}
    return dict(
        sides=sides,
        receipt=receipt,
        checks=validate(receipt["result"], frames, captions),
    )


def summarize(checked):
    """Flag evidence for humans, never award points for the number of details."""
    flags = defaultdict(list)
    observed = {t: 0 for t in TOPICS}
    for clip, audit in checked.items():
        if "invalid" in audit:
            flags["invalid"].append(clip)
            continue
        for topic, check in audit["checks"].items():
            a, b = (check[s]["status"] for s in ("baseline", "candidate"))
            if a == b == "unclear":
                continue
            observed[topic] += 1
            item = [clip, topic]
            if a == b == "omitted":
                flags["both_missed"].append(item)
            if b == "contradicted" or (a == "supported" and b == "omitted"):
                flags["candidate_risk"].append(item)
            if a in ("contradicted", "omitted") and b == "supported":
                flags["candidate_gain"].append(item)
    return dict(n=len(checked), observed=observed, **flags)
