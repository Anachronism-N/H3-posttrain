"""Small map-style dataset for generator rollouts. No TIM or audio dependencies."""
from pathlib import Path
from .io import loads, text_sha


class ImageCaptionPairs:
    """Input JSONL has exactly image and caption. Optional SOL61 sidecars bind by ID.

    Paths in the JSONL are resolved relative to that file. Only metadata and
    byte offsets are indexed; images and paragraphs are loaded on demand.
    """
    def __init__(self, pairs_path, *, rhythm=False):
        self.path = Path(pairs_path).resolve(strict=True)
        self.offsets = []
        with self.path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.strip():
                    raise ValueError("Unexpected blank row")
                self.offsets.append(offset)
        if not self.offsets:
            raise ValueError("Empty pair list")
        self.clocks = None
        if rhythm:
            self.clocks = {}
            with self.path.with_name("rhythm.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    row = loads(line)
                    if row["id"] in self.clocks:
                        raise ValueError("Duplicate rhythm ID")
                    self.clocks[row["id"]] = row
            self.identities = {}
            with self.path.with_name("index.jsonl").open(encoding="utf-8") as stream:
                for i, line in enumerate(stream):
                    meta = loads(line)
                    key = meta["id"]
                    if i != meta["row"] or key in self.identities:
                        raise ValueError("Invalid index")
                    if key in self.clocks and self.clocks[key]["split"] != meta["split"]:
                        raise ValueError("Rhythm split mismatch")
                    self.identities[key] = (i, meta["caption_sha256"])
            if len(self.identities) != len(self) or self.clocks.keys() - self.identities.keys():
                raise ValueError("Inconsistent SOL61 sidecars")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[i])
            pair = loads(stream.readline().decode("utf-8"))
        if (not isinstance(pair, dict) or set(pair) != {"image", "caption"}
                or any(not isinstance(v, str) or not v.strip() for v in pair.values())):
            raise ValueError("Expected image and caption strings")
        image = (self.path.parent / pair["image"]).resolve(strict=True)
        if not image.is_file():
            raise ValueError("Expected an image file")
        pair["image"] = str(image)
        if self.clocks is not None:
            uid = image.stem
            if self.identities.get(uid) != (i, text_sha(pair["caption"])):
                raise ValueError("Pair/index mismatch")
            pair["rhythm"] = self.clocks.get(uid)
        return pair
