"""Build image + unmodified SOL61 caption pairs for video-generator post-training.

Input is one official split plus local images OR original videos. The dataset
archive is never extracted wholesale. Rhythm metadata is optional and separate.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

from .io import file_sha, loads, read_json, text_sha, write_json
from .sol61 import REPO, SPLITS, _rows, _validate_row
from .sol61_rhythm import clock_from_record

REVISION = "a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d"
VERSION = "sol61_choreo_text_v2"
AUDIT = Path(__file__).parent / "configs" / "sol61_source_audit_20261111.json"
SHA = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class Member:
    path: Path
    offset: int
    size: int

    def read(self, maximum):
        if not 0 < self.size <= maximum:
            raise ValueError(f"Suspicious member size: {self.size}")
        with self.path.open("rb") as f:
            f.seek(self.offset)
            data = f.read(self.size)
        if len(data) != self.size:
            raise ValueError("Incomplete member")
        return data


def members(paths, kind):
    """Yield regular files from loose media or seekable uncompressed tar files."""
    def key(p):
        if kind == "beat":
            return p.parent.name if p.name == "beats.json" else None
        exts = {".mp4"} if kind == "video" else {".jpg", ".jpeg", ".png", ".webp"}
        return p.stem if p.suffix.lower() in exts else None

    for root in paths:
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(root)
        for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if not path.is_file():
                continue
            if path.suffix == ".tar":
                with tarfile.open(path, "r:") as tar:
                    for entry in tar:
                        name = key(Path(entry.name))
                        if name and entry.isfile() and not entry.issparse():
                            yield name, Member(path, entry.offset_data, entry.size)
            elif (name := key(path)):
                yield name, Member(path, 0, path.stat().st_size)


def select(captions, split, sources, kind, *, seed, limit, beat_paths=(), require_beats=False):
    """Rank after filtering available media so a single local shard is sufficient."""
    if split not in SPLITS or kind not in ("image", "video") or limit < 1:
        raise ValueError("Invalid split, source type or sample size")
    if require_beats and not beat_paths:
        raise ValueError("Supply a beats directory or tar with --require-beats")
    pool = {}
    for uid, item in members(sources, kind):
        if uid in pool:
            raise ValueError("Ambiguous media ID: " + uid)
        pool[uid] = item
    if not pool:
        raise ValueError("No matching media in the supplied files")
    clocks = {}
    for uid, item in members(beat_paths, "beat"):
        if uid not in pool:
            continue
        raw = loads(item.read(1 << 20).decode("utf-8"))
        if raw.get("id") != uid:
            raise ValueError("Beat path / ID mismatch")
        if raw.get("split") != split:
            continue
        clock = clock_from_record(raw, uid, split)
        if uid in clocks and clocks[uid] != clock:
            raise ValueError("Conflicting beat records for " + uid)
        clocks[uid] = clock

    counts = Counter(media_ids=len(pool))
    seen, candidates = set(), []
    for row in _rows(Path(captions)):
        _validate_row(row, split)
        uid, group = row["id"], row["source_group_id"]
        if uid in seen or row["caption_version"] != VERSION or not SHA.fullmatch(group):
            raise ValueError("Invalid SOL61 identity, version or group: " + uid)
        seen.add(uid)
        counts["caption_rows"] += 1
        if not row["gate"]:
            counts["gate_failed"] += 1
            continue
        if uid not in pool:
            counts["no_local_media"] += 1
            continue
        clock = clocks.get(uid)
        if require_beats and (clock is None or not clock["beats_s"]):
            counts["no_beat_grid"] += 1
            continue
        candidates.append((text_sha(f"{seed}/{uid}"), uid, group))
    # Compact ranking avoids holding all raw captions in memory.
    selected, groups = [], set()
    for _, uid, group in sorted(candidates):
        if group in groups:
            counts["duplicate_video"] += 1
            continue
        groups.add(group)
        if len(selected) < limit:
            selected.append(uid)
    counts["unique_available"] = len(groups)
    if len(selected) < limit:
        raise ValueError(f"Requested {limit} rows, only {len(selected)} eligible: {dict(counts)}")
    ids = set(selected)
    chosen = {r["id"]: r for r in _rows(Path(captions)) if r["id"] in ids}
    return [(chosen[u], pool[u], clocks.get(u)) for u in selected], dict(counts)


def _frame(raw, dest, kind, ffmpeg):
    if kind == "image":
        from PIL import Image
        import io
        with Image.open(io.BytesIO(raw)) as img:
            img.convert("RGB").save(dest)
    else:
        # MP4 moov atoms can be at the end. ffmpeg must be able to seek.
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            inp = Path(tmp) / "clip.mp4"
            inp.write_bytes(raw)
            subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-xerror", "-protocol_whitelist",
                            "file", "-f", "mov", "-i", str(inp), "-map", "0:v:0", "-frames:v", "1",
                            "-threads", "1", "-n", str(dest)], check=True, timeout=90)
    if not dest.is_file() or not dest.stat().st_size:
        raise ValueError("No decoded frame")


def _line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(captions, split, sources, kind, out, *, limit=8, seed=42, beat_paths=(),
            require_beats=False, ffmpeg="ffmpeg", local_subset=False):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    digest = file_sha(captions)
    expected = read_json(AUDIT)["source_files"][split]["sha256"]
    if not local_subset and digest != expected:
        raise ValueError("Unexpected split SHA256. For an explicit local subset use --local-subset.")
    picks, counts = select(captions, split, sources, kind, seed=seed, limit=limit,
                           beat_paths=beat_paths, require_beats=require_beats)
    if file_sha(captions) != digest:
        raise ValueError("Captions changed during selection")
    report = dict(schema="sol61_image_caption_v1", dataset=REPO, caption_version=VERSION,
                  caption_sha256=digest, official_caption_sha_match=digest == expected,
                  target_revision=REVISION, split=split, saved=len(picks), seed=seed,
                  side_convention="image_space", source=kind, counts=counts, with_beats=0,
                  source_video_hash_checked=kind == "video", require_beats=require_beats,
                  song_or_identity_disjoint_verified=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".sol61-") as tmp:
        stage = Path(tmp) / "output"
        (stage / "images").mkdir(parents=True)
        smoke = []
        with ((stage/"pairs.jsonl").open("x", encoding="utf-8") as pairs,
              (stage/"index.jsonl").open("x", encoding="utf-8") as index,
              (stage/"rhythm.jsonl").open("x", encoding="utf-8") as rhythm):
            for pos, (row, item, clock) in enumerate(picks):
                uid, caption = row["id"], row["motion_caption"]
                raw = item.read(256 << 20)
                if kind == "video" and hashlib.sha256(raw).hexdigest() != row["source_group_id"]:
                    raise ValueError("Reference video SHA mismatch: " + uid)
                rel = Path("images") / (uid + ".png")
                _frame(raw, stage/rel, kind, ffmpeg)
                _line(pairs, {"image": rel.as_posix(), "caption": caption})
                _line(index, dict(row=pos, id=uid, split=split, source_group_id=row["source_group_id"],
                                  caption_version=VERSION, image_sha256=file_sha(stage/rel),
                                  caption_sha256=text_sha(caption), gestures=row["gestures"],
                                  has_beats=bool(clock and clock["beats_s"])))
                if clock is not None:
                    _line(rhythm, clock)
                    report["with_beats"] += int(bool(clock["beats_s"]))
                if len(smoke) < 3:
                    smoke.append(dict(id=uid, image_path=str(out/rel), motion_caption=caption,
                                      caption_version=VERSION))
        write_json(stage/"h3_smoke.json", smoke)
        write_json(stage/"report.json", report)
        stage.rename(out)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captions", required=True, type=Path)
    p.add_argument("--split", choices=SPLITS, required=True)
    media = p.add_mutually_exclusive_group(required=True)
    media.add_argument("--images", type=Path, nargs="+")
    media.add_argument("--videos", type=Path, nargs="+")
    p.add_argument("--beats", type=Path, nargs="+", default=[])
    p.add_argument("--require-beats", action="store_true")
    p.add_argument("--local-subset", action="store_true", help="Allow explicitly unpinned caption subset")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    report = prepare(args.captions, args.split, args.images or args.videos,
                     "image" if args.images else "video", args.out,
                     limit=args.limit, seed=args.seed, beat_paths=args.beats,
                     require_beats=args.require_beats, ffmpeg=args.ffmpeg, local_subset=args.local_subset)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
