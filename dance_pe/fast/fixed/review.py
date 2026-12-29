"""Portable paired spot checks. The page contains private thumbnails and text."""

import base64
import hashlib
import io
import json
from pathlib import Path

from PIL import Image


def thumbnail(path):
    buf = io.BytesIO()
    with Image.open(path) as im:
        im.thumbnail((216, 396))
        im.save(buf, "JPEG", quality=76)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def write_review(path, inputs, results, bank):
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    rows = []
    for k, r in results.items():
        folder = inputs / k
        frames = json.loads((folder / "input.json").read_text())["judge"]
        sides = ["baseline", "candidate"]
        if hashlib.sha256(k.encode()).digest()[0] % 2:
            sides.reverse()
        rows.append(
            dict(
                id=k,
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
