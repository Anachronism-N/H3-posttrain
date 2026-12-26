"""Rebuild finished annotations from the original pixels, poses and receipts, fully offline."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from . import astra, astra_batch, astra_client, batch


def no_request(*args):
    # Never instantiate an app server, even if an image encoder version changed.
    raise astra_client.StopBatch("Offline receipt mismatch")


def replay(root, poses, directory):
    uid = batch.check_uid(directory.name)
    old = json.loads((directory / "final.json").read_text())
    row, pose = astra_batch.fetch_row(root, uid, poses)
    with tempfile.TemporaryDirectory(prefix="pe-audit-") as tmp:
        folder = Path(tmp)
        shutil.copytree(directory / "calls", folder / "calls")
        res = astra.run(row, root / "media" / (uid + ".mp4"), pose, folder, no_request)
        if old != res:
            raise ValueError("Final differs " + uid)
        for name in [
            "subject",
            "watch",
            "ms",
            "review",
            "focus",
            "flow",
            "language",
            "english",
        ]:
            key = name + ".json"
            if json.loads((folder / key).read_text()) != json.loads(
                (directory / key).read_text()
            ):
                raise ValueError(key + " differs " + uid)
    return len(res["events"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "poses", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--id",
        action="append",
        default=[],
        help="Restrict audit to one or more clip IDs",
    )
    args = parser.parse_args()
    data = args.out / "data"
    folders = (
        [data / batch.check_uid(u) for u in args.id]
        if args.id
        else sorted(p.parent for p in data.glob("*/final.json"))
    )
    if not folders:
        parser.error("No completed clips")
    count = 0
    for directory in folders:
        count += replay(args.root, args.poses, directory)
        print("ok", directory.name, flush=True)
    print("verified", len(folders), "events", count)
