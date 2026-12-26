"""Freeze every MS4 row into a resumable queue. Never use a quality filter for admission."""

import argparse
import gzip
import json
import os
import sqlite3
import zlib
from collections import Counter
from pathlib import Path

from .batch import check_uid
from .model import save


def build(ms, root):
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "corpus.sqlite"
    if dest.exists():
        raise FileExistsError(dest)
    tmp = root / "corpus.building"
    db = sqlite3.connect(tmp, timeout=60)
    db.executescript("""CREATE TABLE IF NOT EXISTS clips (
      seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, split TEXT NOT NULL, sha TEXT NOT NULL,
      shard TEXT NOT NULL, pos INTEGER NOT NULL);
      CREATE INDEX IF NOT EXISTS splits ON clips(split);
      CREATE TABLE IF NOT EXISTS fullrows(id TEXT PRIMARY KEY, payload BLOB NOT NULL);
    """)
    idx = 0
    tally = Counter()
    files = sorted((ms / "text").glob("pose_*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(ms / "text")
    with db:
        db.execute("delete from clips")
        for f in files:
            if not (ms / "data" / f.name).is_file():
                raise FileNotFoundError(f.name)
            parts = []
            with gzip.open(f, "rb") as source:
                for i, line in enumerate(source, 1):
                    row = json.loads(line)
                    if row["line"] != i or row["shard"] != f.name:
                        raise ValueError("MS4 line mismatch")
                    idx += 1
                    tally[row["split"]] += 1
                    parts.append(
                        (
                            idx,
                            check_uid(row["id"]),
                            row["split"],
                            row["video_sha256"],
                            f.name,
                            i,
                        )
                    )
            db.executemany("insert into clips values (?,?,?,?,?,?)", parts)
    if (ms / "summary.json").exists() and tally != json.loads(
        (ms / "summary.json").read_text()
    )["split"]:
        raise ValueError("Missing source records")
    db.close()
    os.replace(tmp, dest)
    save(
        root / "inventory.json",
        {"count": idx, "split": dict(tally), "shards": len(files)},
    )
    print("indexed", idx, tally, flush=True)


def fill(ms, root):
    dest = root / "corpus.sqlite"
    if not dest.is_file():
        raise FileNotFoundError(dest)
    db = sqlite3.connect(dest, timeout=60)
    db.execute("pragma journal_mode=WAL")
    db.execute("pragma synchronous=NORMAL")
    for i, f in enumerate(sorted((ms / "data").glob("pose_*.jsonl.gz"))):
        info = list(
            db.execute(
                "select id,sha,split from clips where shard=? order by pos", (f.name,)
            )
        )
        n = db.execute(
            "select count(*) from clips c join fullrows f on f.id=c.id where c.shard=?",
            (f.name,),
        ).fetchone()[0]
        if n == len(info):
            continue
        with gzip.open(f, "rb") as source:
            batch = []
            for (uid, sha, split), line in zip(info, source, strict=True):
                row = json.loads(line)
                if (row["id"], row["video_sha256"], row["split"]) != (uid, sha, split):
                    raise ValueError(f"Corrupt record {uid}")
                batch.append((uid, zlib.compress(line, 1)))
            with db:
                db.executemany("insert or replace into fullrows values (?,?)", batch)
        print(i, f.name, len(info), flush=True)
    print("full", db.execute("select count(*) from fullrows").fetchone()[0], flush=True)
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ms", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if not a.resume:
        build(a.ms, a.out)
    fill(a.ms, a.out)
