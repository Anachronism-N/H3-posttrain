"""Score a set of captions against pose proxies without modifying judge scores."""

import argparse
import io
from collections import Counter
from pathlib import Path

import numpy as np

from dance_pe.model import save

from ..generate import batch, load
from ..prepare import load_ms, verified
from .parser import parse
from .score import evaluate, metrics
from .skeleton import extract


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["ids", "poses", "ms", "captions", "out"]:
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--factor", type=float, default=1.0)
    a = p.parse_args()
    ids = a.ids.read_text().split()
    ms = load_ms(a.ms, ids)
    rows = load(a.captions)

    def work(s):
        data = verified(a.poses / (s + ".npz"), ms[s]["pose_sha256"])
        with np.load(io.BytesIO(data)) as pose:
            ref = extract(pose, ms[s], a.factor)
        doc = parse(rows[s]["caption"], a.out / "cache")
        result = evaluate(doc, ref)
        return {
            **result,
            "reference": ref,
            "parsed": doc,
            "metrics": metrics(result["counts"]),
        }

    details = batch(ids, work, a.workers)
    counts = Counter()
    for row in details.values():
        counts.update(row["counts"])
    save(
        a.out / f"metrics-{a.factor:g}.json",
        {
            "threshold_factor": a.factor,
            "metrics": metrics(counts),
            "counts": counts,
            "details": details,
        },
    )


if __name__ == "__main__":
    main()
