"""Resumable full-corpus dispatch with an account-wide remaining-week guard."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import fcntl
import json
import sqlite3
import threading
import time
import traceback
import zlib
from collections import Counter
from pathlib import Path

from . import astra, batch
from . import astra_client as api
from .model import encode, save


def log(path, **row):
    row["time"] = int(time.time())
    with path.open("a", encoding="utf8") as f:
        f.write(encode(row) + "\n")


def read(path):
    return json.loads(path.read_text())


def cap(limit, used, stop_at):
    remaining = stop_at - used
    if remaining <= 0:
        return 0
    if remaining <= 1:
        return 1
    if remaining <= 2:
        return min(3, limit)
    if remaining <= 4:
        return min(6, limit)
    return limit


class Budget:
    def __init__(self, out, until, stop_at):
        self.out = out
        self.until = until
        self.stop_at = stop_at
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.reason = None
        self.when = 0
        self.identity = None
        self.last = None
        self.active = 0
        self.client = None
        self.max_workers = 1
        self.total = 0

    def stop(self, reason):
        if not self.stopped.is_set():
            self.reason = reason
            self.stopped.set()
            log(self.out / "budget.jsonl", event="stop", reason=reason, used=self.last)
            print("stop", reason, self.last, flush=True)

    def refresh(self, force=False):
        # This reader is separate from inference. Never bill a new call on stale data.
        if self.stopped.is_set():
            raise api.StopBatch(self.reason)
        if (self.out / "STOP").exists() or time.time() >= self.until:
            raise api.StopBatch("manual or time limit")
        with self.lock:
            interval = (
                8 if self.last is not None and self.last >= self.stop_at - 3 else 25
            )
            if not force and time.monotonic() - self.when < interval:
                return self.last
            for retry in range(3):
                try:
                    if self.client is None:
                        self.client = api.Client()
                    used, reset, acct = self.client.limits()
                    break
                except (api.ServiceError, OSError, KeyError) as ex:
                    if self.client is not None:
                        self.client.close()
                    self.client = None
                    if retry == 2:
                        raise api.StopBatch("Usage unavailable") from ex
                    time.sleep(2**retry)
            if self.identity is not None and (acct, reset) != self.identity:
                raise api.StopBatch("Account or week changed")
            if not acct:
                raise api.StopBatch("Missing account")
            self.identity = (acct, reset)
            self.when = time.monotonic()
            self.last = used if self.last is None else max(self.last, used)
            log(
                self.out / "budget.jsonl",
                event="poll",
                used=used,
                reset=reset,
                inflight=self.active,
                started=self.total,
                ceiling=self.stop_at,
            )
            if self.last >= self.stop_at:
                raise api.StopBatch("Weekly reserve reached")
            return self.last

    def infer(self, client, prompt, images, schema):
        while True:
            used = self.refresh()
            with self.lock:
                if self.stopped.is_set() or time.time() >= self.until:
                    raise api.StopBatch("Stopped")
                if self.active < cap(self.max_workers, used, self.stop_at):
                    self.active += 1
                    self.total += 1
                    break
            self.stopped.wait(1)
        ts = time.time()
        try:
            # No long tail after the requested wall-clock deadline.
            packet = client.infer(
                prompt,
                images,
                schema,
                timeout=min(1200 if images else 360, self.until + 20 - ts),
            )
            log(
                self.out / "requests.jsonl",
                status="ok",
                images=len(images),
                elapsed=packet["elapsed"],
                usage=packet["usage"],
                model=packet["model"],
                effort=packet["effort"],
                streamed=client.has_progress,
            )
            return packet
        except Exception as exc:
            log(
                self.out / "requests.jsonl",
                status=type(exc).__name__,
                images=len(images),
                elapsed=round(time.time() - ts, 2),
                streamed=client.has_progress,
            )
            raise
        finally:
            with self.lock:
                self.active -= 1

    def close(self):
        if self.client is not None:
            self.client.close()


def fetch_row(root, uid, poses):
    p = root / "rows" / (uid + ".json")
    if p.exists():
        row = read(p)
    else:
        db = sqlite3.connect(
            "file:" + str(root / "corpus.sqlite") + "?mode=ro", uri=True, timeout=25
        )
        try:
            record = db.execute(
                "select payload from fullrows where id=?", (uid,)
            ).fetchone()
            if not record:
                raise ValueError("MS4 index incomplete")
            row = json.loads(zlib.decompress(record[0]))
        finally:
            db.close()
    if row["id"] != uid:
        raise ValueError("Wrong source id")
    local = root / "poses" / (uid + ".npz")
    pose = local.read_bytes() if local.exists() else batch.pose_bytes(poses, row)
    return row, pose


def do_one(uid, args, budget):
    folder = args.out / "data" / uid
    client = None

    def call(prompt, images, schema):
        nonlocal client
        if client is None:
            client = api.Client()
        return budget.infer(client, prompt, images, schema)

    try:
        row, pose = fetch_row(args.root, uid, args.poses)
        res = astra.run(row, args.root / "media" / (uid + ".mp4"), pose, folder, call)
        return len(res["events"]), res["split"]
    finally:
        if client is not None:
            client.close()


def eligible(args, done, flight, later, skip):
    candidates = []
    for video in (args.root / "media").glob("*.mp4"):
        uid = batch.check_uid(video.stem)
        if uid not in args.source or uid in done or uid in flight or uid in skip:
            continue
        if later.get(uid, 0) > time.time():
            continue
        target = args.out / "data" / uid
        staged = (
            0
            if (target / "review.json").exists()
            else 1
            if (target / "watch.json").exists()
            else 2
        )
        candidates.append((staged, args.prefer.get(uid, 10000), uid))
    return [uid for _, _, uid in sorted(candidates)]


def dispatch(args):
    db = sqlite3.connect(
        "file:" + str(args.root / "corpus.sqlite") + "?mode=ro", uri=True
    )
    args.source = {uid for (uid,) in db.execute("select id from clips")}
    db.close()
    if len(args.source) != read(args.root / "inventory.json")["count"]:
        raise RuntimeError("Queue count mismatch")
    args.prefer = (
        {uid: k for k, uid in enumerate(read(args.priority))} if args.priority else {}
    )
    done = {p.parent.name for p in (args.out / "data").glob("*/final.json")}
    budget = Budget(args.out, args.until, 100 - args.reserve)
    settings = args.out / "workers.json"
    errors = Counter()
    later = {}
    skip = set()
    pool = cf.ThreadPoolExecutor(args.workers)
    flight = {}
    last_dump = 0
    last_started = 0
    recent = []
    try:
        while True:
            for uid, job in list(flight.items()):
                if not job.done():
                    continue
                del flight[uid]
                try:
                    count, split = job.result()
                    done.add(uid)
                    recent.append(True)
                    log(
                        args.out / "results.jsonl",
                        id=uid,
                        events=count,
                        split=split,
                        status="ok",
                    )
                    print(
                        time.strftime("%H:%M:%S"),
                        len(done),
                        uid,
                        count,
                        split,
                        "used",
                        budget.last,
                        flush=True,
                    )
                except api.StopBatch as e:
                    budget.stop(str(e))
                except Exception as e:  # noqa: BLE001 - isolate per-clip failures and record for retry
                    errors[uid] += 1
                    recent.append(False)
                    desc = type(e).__name__ + " " + str(e)[:160]
                    log(
                        args.out / "results.jsonl",
                        id=uid,
                        status="error",
                        error=desc,
                        attempt=errors[uid],
                        where=traceback.extract_tb(e.__traceback__)[-1].lineno,
                    )
                    print("error", uid, desc, flush=True)
                    if errors[uid] >= 3:
                        skip.add(uid)
                    later[uid] = time.time() + min(180, 15 * 2 ** errors[uid])
            if len(recent) >= 8 and not any(recent[-8:]):
                budget.stop("Repeated failures, inspect results")
            if not budget.stopped.is_set():
                try:
                    budget.refresh()
                except api.StopBatch as e:
                    budget.stop(str(e))
            if budget.stopped.is_set() and not flight:
                break
            desired = args.workers
            if settings.exists():
                try:
                    desired = min(args.workers, max(1, int(read(settings)["workers"])))
                except (ValueError, KeyError):
                    pass
            budget.max_workers = desired
            max_jobs = cap(desired, budget.last or 0, budget.stop_at)
            if time.time() > args.until - 240:
                max_jobs = 0
                if not flight:
                    budget.stop("Time to drain")
            if (
                not budget.stopped.is_set()
                and len(flight) < max_jobs
                and time.time() > last_started + 1
            ):
                ids = eligible(args, done, flight, later, skip)
                if ids:
                    uid = ids[0]
                    flight[uid] = pool.submit(do_one, uid, args, budget)
                    last_started = time.time()
                    log(args.out / "results.jsonl", id=uid, status="start")
                elif len(done) >= len(args.source):
                    budget.stop("Full corpus complete")
            if time.time() > last_dump + 5:
                save(
                    args.out / "live.json",
                    {
                        "total": len(args.source),
                        "done": len(done),
                        "errors": dict(errors),
                        "inflight": list(flight),
                        "used": budget.last,
                        "until": args.until,
                        "workers": desired,
                        "active": budget.active,
                        "ts": int(time.time()),
                        "stop": budget.reason,
                    },
                )
                last_dump = time.time()
            if budget.stopped.is_set():
                time.sleep(1)
            else:
                budget.stopped.wait(0.7)
    finally:
        budget.stop("Worker shutdown")
        pool.shutdown(wait=True, cancel_futures=True)
        budget.close()
        save(
            args.out / "live.json",
            {
                "total": len(args.source),
                "done": len(done),
                "errors": dict(errors),
                "inflight": [],
                "used": budget.last,
                "until": args.until,
                "ts": int(time.time()),
                "stop": budget.reason,
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["root", "out", "poses"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--priority", type=Path)
    p.add_argument("--reserve", type=int, default=5)
    p.add_argument("--until", type=int, required=True)
    args = p.parse_args()
    if not 1 <= args.workers <= 32 or not 5 <= args.reserve < 100:
        p.error("Invalid concurrency or reserve")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dispatch(args)


if __name__ == "__main__":
    main()
