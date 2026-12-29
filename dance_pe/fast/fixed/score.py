"""One-to-one alignment with a partial order over non-overlapping video intervals."""

from functools import lru_cache


def ratio(n, d):
    return n / d if d else None


def attributes(v, t):
    # A vertical endpoint and a horizontal trajectory can both be true.
    def kind(x):
        if x.startswith("to_"):
            return "path"
        return "facing" if x in ("front", "profile", "back") else "position"

    if "?" not in (v["screen"], t["screen"]):
        yield v["screen"] == t["screen"]
    a, b = v["target"], t["target"]
    if "?" not in (a, b) and kind(a) == kind(b):
        yield a == b


def align(video, text, *, ordered=True, spatial=True):
    """Return (video index, caption index) pairs. At most 8 video and 8 text events.

    A used reference cannot be reused. A later phase must not precede an
    already-matched interval. Simultaneous claims require overlapping evidence.
    Within a phase the order of the caption's clauses is irrelevant.
    """
    if len(video) > 8 or len(text) > 8:
        raise ValueError("Exceeded alignment budget")
    options = []
    for t in text:
        row = []
        for i, v in enumerate(video):
            if t["action"] == "other" or t["action"] != v["action"]:
                continue
            known = list(attributes(v, t))
            if spatial and not all(known):
                continue
            row.append((i, sum(known)))
        options.append(row)

    # Bit sets make the cost independent of the number of pose tracks.
    later = [
        sum(1 << j for j, x in enumerate(video) if x["start"] >= v["end"])
        for v in video
    ]
    earlier = [
        sum(1 << j for j, x in enumerate(video) if x["end"] <= v["start"])
        for v in video
    ]

    @lru_cache(None)
    def best(c, used, concurrent):
        if c == len(text):
            return 0, 0, ()
        same_next = c + 1 < len(text) and text[c]["phase"] == text[c + 1]["phase"]
        result = best(c + 1, used, concurrent if same_next else 0)
        for i, specificity in options[c]:
            bit = 1 << i
            if used & bit:
                continue
            if ordered and (used & later[i] or concurrent & earlier[i]):
                continue
            n, quality, tail = best(
                c + 1, used | bit, (concurrent | bit) if same_next else 0
            )
            alt = (n + 1, quality + specificity, ((i, c),) + tail)
            if alt[:2] > result[:2]:
                result = alt
        return result

    return best(0, 0, 0)[2]


def score(video, text, pose, landmarks=()):
    pairs = align(video, text)
    free = align(video, text, ordered=False)
    action_only = align(video, text, ordered=False, spatial=False)
    refs = [i for i, v in enumerate(video) if v["action"] != "other"]
    claims = [i for i, t in enumerate(text) if t["action"] != "other"]
    n, m, hit = len(refs), len(claims), len(pairs)
    # An unknown video is unevaluable. An empty candidate against visible
    # events has zero recall. There is no artificial credit for abstention.
    matched_v = {v for v, c in pairs}
    matched_c = {c for v, c in pairs}
    supported = [i for i in refs if pose[i]["status"] == "supported"]
    missed = sorted(set(refs) - matched_v)
    unmatched = sorted(set(claims) - matched_c)
    # This check also sees large movements missed by the visual extractor.
    missed_pose = sorted(set(landmarks) - {e["action"] for e in text})
    return dict(
        n_landmarks=len(landmarks),
        missed_pose=missed_pose,
        n_ref=n,
        n_claim=m,
        matches=hit,
        pairs=pairs,
        precision=ratio(hit, m) if n else None,
        recall=ratio(hit, n),
        f1=ratio(2 * hit, n + m) if n else None,
        comparable=ratio(m, len(text)),
        untyped=len(text) - m,
        missed=missed,
        unmatched=unmatched,
        # Separate missing actions from actions lost to order or attributes.
        missing_actions=sorted(set(refs) - {v for v, c in action_only}),
        extra_actions=sorted(set(claims) - {c for v, c in action_only}),
        action_pairs=action_only,
        unordered_pairs=free,
        spatial_loss=len(action_only) - len(free),
        order_loss=len(free) - hit,
        pose_supported=supported,
        pose_hits=len(set(supported) & matched_v),
        pose_recall=ratio(len(set(supported) & matched_v), len(supported)),
        # Keep specificity observable. '?' does not count as an explicit match.
        detail_hits=sum(
            video[v][k] != "?" and video[v][k] == text[c][k]
            for v, c in pairs
            for k in ("target", "screen")
        ),
        detail_refs=sum(video[v][k] != "?" for v in refs for k in ("target", "screen")),
    )
