"""Read verified, silent RGB members from the pinned dance-data video tars in bounded ranges."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tarfile
import time
from pathlib import Path

from .model import save

REV = "a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d"


def fetch(host, part, lo, hi):
    if host not in ("hf-mirror.com", "huggingface.co"):
        raise ValueError("Unknown dataset host")
    url = f"https://{host}/datasets/avagelion/dance-data/resolve/{REV}/videos_tars/part_{part:04d}.tar"
    n = hi - lo
    result = subprocess.run(
        [
            "curl",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fsSL",
            "--max-time",
            "90",
            "--connect-timeout",
            "8",
            "--max-filesize",
            str(n),
            "--range",
            f"{lo}-{hi - 1}",
            url,
        ],
        capture_output=True,
        check=False,
        timeout=100,
    )
    if result.returncode or len(result.stdout) != n:
        raise OSError(
            f"Range unavailable, curl {result.returncode}, {len(result.stdout)} of {n}"
        )
    return result.stdout


def headers(payload, base):
    for m in re.finditer(rb"([A-Za-z]{16})\.mp4\x00", payload):
        off = m.start()
        if (off + base) % 512 or off + 512 > len(payload):
            continue
        try:
            ti = tarfile.TarInfo.frombuf(payload[off : off + 512], "utf8", "strict")
        except tarfile.HeaderError:
            continue
        uid = m[1].decode()
        if ti.isfile() and ti.name == uid + ".mp4" and 0 < ti.size <= 16 * 1024**2:
            yield uid, off + 512, ti.size


def more(root, parts, host, state, part):
    size = parts[part]
    start = state.get(str(part), 0)
    if start >= size:
        return []
    hi = min(start + 12 * 1024 * 1024, size)
    data = fetch(host, part, start, hi)
    db = sqlite3.connect(root / "corpus.sqlite", timeout=60)
    found = []
    resume = hi
    for uid, off, n in headers(data, start):
        if off + n > len(data):
            resume = start + off - 512
            if resume == start:
                data += fetch(host, part, hi, start + off + n)
                resume = start + off + (n + 511) // 512 * 512
            else:
                break
        row = db.execute("select sha from clips where id=?", (uid,)).fetchone()
        if row is None:
            continue
        dest = root / "media" / (uid + ".mp4")
        if dest.exists():
            continue
        blob = data[off : off + n]
        if hashlib.sha256(blob).hexdigest() != row[0]:
            raise ValueError("MS4 RGB hash mismatch " + uid)
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(blob)
        os.replace(tmp, dest)
        found.append(uid)
    db.close()
    state[str(part)] = resume
    return found


def prefetch(args):
    root = args.root
    parts = {
        int(r["path"][-8:-4]): r["size"] for r in json.loads(args.sizes.read_text())
    }
    path = root / "video_cursor.json"
    state = json.loads(path.read_text()) if path.exists() else {}
    (root / "media").mkdir(exist_ok=True)
    fails = 0
    if not (root / "corpus.sqlite").is_file():
        raise FileNotFoundError(root / "corpus.sqlite")
    while time.time() < args.until and not (args.out / "STOP").exists():
        if shutil.disk_usage(root).free < 30 * 1024**3:
            break
        pending = sum(
            1
            for p in (root / "media").glob("*.mp4")
            if not (args.out / "data" / p.stem / "final.json").is_file()
        )
        if pending >= args.ahead:
            if args.once:
                return
            time.sleep(15)
            continue
        ready = [k for k in parts if state.get(str(k), 0) < parts[k]]
        if not ready:
            break
        idx = state.get("index", 0) % len(ready)
        part = ready[idx]
        state["index"] = idx + 1
        try:
            found = more(root, parts, args.host, state, part)
            save(path, state)
            print(
                "fetched", part, len(found), "ready", pending + len(found), flush=True
            )
            fails = 0
        except (OSError, subprocess.TimeoutExpired) as exc:
            print("fetch error", part, str(exc)[:100], flush=True)
            fails += 1
            if fails >= 8:
                raise
            time.sleep(min(20, fails * 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", type=Path, required=True)
    p.add_argument(
        "--host", choices=["huggingface.co", "hf-mirror.com"], default="huggingface.co"
    )
    p.add_argument("--ahead", type=int, default=64)
    p.add_argument("--until", type=int, required=True, help="UTC epoch second")
    p.add_argument("--once", action="store_true")
    prefetch(p.parse_args())
