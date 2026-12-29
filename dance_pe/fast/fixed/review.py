"""Portable paired spot checks. The page contains private thumbnails and text."""

import base64
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from .open_review import assignment


def binding(report, results, checked, name):
    data = [
        report["bank_sha256"],
        report["judge_sha256"],
        report["detail_sha256"],
        results,
        checked,
        name,
    ]
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def thumbnail(path):
    buf = io.BytesIO()
    with Image.open(path) as im:
        im.thumbnail((216, 396))
        im.save(buf, "JPEG", quality=76)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def write_review(path, inputs, results, bank, review_id, checked, tags, details):
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    rows = []
    for k, r in results.items():
        folder = inputs / k
        frames = json.loads((folder / "input.json").read_text())["judge"]
        sides = assignment(k, review_id)
        signals = bank[k].get("signals", {})
        zoom = {
            f: base64.b64encode(img).decode("ascii") for f, img in details[k].items()
        }
        rows.append(
            dict(
                id=k,
                review_id=review_id,
                flags=tags[k],
                windows={t: v for t, v in signals.items() if t != "crops"},
                audit={t: v for t, v in checked.get(k, {}).items() if t != "receipt"},
                zoom=zoom,
                frames=frames,
                images=[thumbnail(folder / f"{f}.jpg") for f in frames],
                refs=bank[k]["events"],
                checks=[c["status"] for c in bank[k]["pose"]],
                sides=[
                    dict(
                        name=s,
                        **{
                            key: value
                            for key, value in r[s].items()
                            if key != "receipt"
                        },
                    )
                    for s in sides
                ],
            )
        )
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    path.write_text(template.replace("/*REPORT*/", payload), encoding="utf8")
