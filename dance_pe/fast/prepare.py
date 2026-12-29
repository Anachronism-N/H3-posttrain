"""Prepare one directory per verified clip. No model server required."""

import argparse
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from dance_pe.model import save
from dance_pe.motion import english

from .features import features


def load_ms(path, ids):
    wanted = set(ids)
    if (
        len(wanted) != len(ids)
        or not ids
        or any(not re.fullmatch(r"[A-Za-z0-9_-]+", k) for k in ids)
    ):
        raise ValueError(
            "Expected unique nonempty clip IDs with letters, digits, dash or underscore"
        )
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["id"]
            if key in wanted:
                if key in rows:
                    raise ValueError(f"Duplicate MS row {key}")
                rows[key] = row
    if rows.keys() != wanted:
        raise ValueError(f"Missing MS rows {wanted - rows.keys()}")
    return rows


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Hash mismatch: {path}")
    return data


def dense_frames(extra):
    """F0..80 at 8 fps, plus the highest-ranked odd pose/risk frames."""
    odd = [int(i) for i in extra if i % 2]
    return sorted(list(range(0, 81, 2)) + odd[:7])


def prepare(ms, videos, poses, d, *, fixed=False):
    k = ms["id"]
    vid = verified(videos / (k + ".mp4"), ms["video_sha256"])
    with np.load(
        io.BytesIO(verified(poses / (k + ".npz"), ms["pose_sha256"]))
    ) as archive:
        pose = {name: archive[name] for name in ["xy", "valid", "score", "bbox"]}
    rgb = np.frombuffer(
        subprocess.check_output(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-threads",
                "2",
                "-i",
                "pipe:0",
                "-frames:v",
                "82",
                "-vf",
                "scale=384:704:flags=area",
                "-filter_threads",
                "2",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ],
            input=vid,
        ),
        np.uint8,
    ).reshape(81, 704, 384, 3)
    gray = np.stack(
        [np.asarray(Image.fromarray(im).convert("L").resize((176, 320))) for im in rgb]
    ).astype("f")
    b = pose["bbox"] / 4
    lo = np.nanpercentile(b[:, :2], 5, axis=0)
    hi = np.nanpercentile(b[:, 2:], 95, axis=0)
    lo, hi = lo - (hi - lo) * 0.2, hi + (hi - lo) * 0.2
    y, x = np.mgrid[8:320:16, 8:176:16]
    mask = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])

    def score(a):
        z = abs(a).reshape(20, 16, 11, 16).mean((1, 3))[mask]
        return float(np.sort(z)[-4:].mean()) if z.size else 0.0

    anchor = list(range(0, 81, 4))
    rows = []
    for i in anchor[:-1]:
        left, m, r = gray[[i, i + 2, i + 4]]
        rows.append(
            {
                "frame": i + 2,
                "change": score(m - left) + score(r - m),
                "residual": score(m - (left + r) / 2),
            }
        )
    raw = english(ms)
    extra, h = features(pose, raw, rows)
    frames = sorted(anchor + list(extra))
    assert len(set(frames)) == len(frames) <= 37
    judge = np.linspace(0, 80, 32).round().astype(int).tolist()

    if fixed:
        frames = judge = dense_frames(extra)
        extra = {i: reason for i, reason in extra.items() if i in frames and i % 2}

    d.mkdir(parents=True, exist_ok=True)
    (d / "input.json").unlink(missing_ok=True)
    for n in sorted(set(frames + judge)):
        Image.fromarray(rgb[n]).save(d / f"{n}.jpg", quality=89)
    save(
        d / "input.json",
        {
            "id": k,
            "frames": frames,
            "extra": extra,
            "judge": judge,
            "hints": h,
            "video_sha256": ms["video_sha256"],
            "pose_sha256": ms["pose_sha256"],
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ["ms", "videos", "poses", "out", "ids"]:
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument(
        "--fixed",
        action="store_true",
        help="8 fps + up to 7 extra frames, shared by generation and evaluation",
    )
    a = p.parse_args()
    ids = a.ids.read_text().split()
    for key, ms in load_ms(a.ms, ids).items():
        prepare(ms, a.videos, a.poses, a.out / key, fixed=a.fixed)


if __name__ == "__main__":
    main()
