"""Small offline fixture covering index, ordering, stage receipts and publication."""

import gzip
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from dance_pe import astra as a
from dance_pe import astra_batch, astra_export, astra_index, astra_ms
from dance_pe import astra_client as api
from dance_pe.model import encode, save


class Pipeline(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        self.ms = self.d / "ms"
        self.root = self.d / "root"
        self.out = self.d / "out"
        self.sha = hashlib.sha256(b"fixture").hexdigest()
        self.ids = ["A" * 16, "B" * 16, "C" * 16]
        self.rows = []
        self.file = "pose_0000.jsonl.gz"
        for name in ("text", "data"):
            (self.ms / name).mkdir(parents=True)
        (self.root / "media").mkdir(parents=True)
        with (
            gzip.open(self.ms / "text" / self.file, "wt") as text,
            gzip.open(self.ms / "data" / self.file, "wt") as data,
        ):
            for i, uid in enumerate(self.ids):
                row = {
                    "id": uid,
                    "split": ["train", "val", "train"][i],
                    "video_sha256": self.sha,
                    "pose_sha256": "pose",
                    "pose_archive": "pose_0000.tar",
                    "fps": 16,
                    "frame_count": 81,
                    "extra": [],
                    "events": [],
                    "active_intervals": [],
                    "relations": [],
                }
                data.write(encode(row) + "\n")
                text.write(encode(dict(row, shard=self.file, line=i + 1)) + "\n")
                self.rows.append(row)
                (self.root / "media" / (uid + ".mp4")).write_bytes(b"fixture")
        save(self.ms / "summary.json", {"split": {"train": 2, "val": 1}})
        astra_index.build(self.ms, self.root)
        astra_index.fill(self.ms, self.root)

    def annotate(self, i=0):
        row = self.rows[i]
        d = self.out / "data" / row["id"]
        xy = np.full((81, 134, 2), np.nan)
        save(d / "ms.json", [])
        blind = {
            "subject": "Solo",
            "conditions": [],
            "observations": [
                {"start": 0, "end": 60, "action": "Raise one arm.", "unclear": ""},
                {"start": 40, "end": 80, "action": "Bend both knees.", "unclear": ""},
            ],
        }
        review = {
            "events": [
                {"start": 0, "text": "Raise one arm.", "unclear": ""},
                {"start": 40, "text": "Bend both knees.", "unclear": ""},
            ]
        }
        flow = {
            "changes": [{"index": 1, "text": "Straighten both knees."}],
            "review_indices": [0],
        }
        response = iter((blind, review, flow))

        def infer(*args):
            return {
                "answer": next(response),
                "model": api.MODEL,
                "effort": api.EFFORT,
                "usage": {"totalTokens": 123},
            }

        with (
            patch.object(a, "cards", return_value=[b"x"] * 9),
            patch.dict("os.environ", {"PE_OFFLINE": "0"}),
        ):
            notes, subject, conditions, k1 = a.blind(d, None, infer)
            events, locations, k2 = a.verify(
                d, None, xy, [], notes, subject, conditions, infer
            )
            text, flags, k3 = a.language(d, events, infer)
        final = a.assemble(
            row, xy, [], notes, events, locations, text, flags, conditions
        )
        final["receipts"] = [k1, k2, k3]
        save(d / "final.json", final)
        return d

    def test_publish_complete_and_keep_unsampled(self):
        astra_index.fill(self.ms, self.root)
        d = self.annotate()
        self.assertTrue(
            astra_ms.english_row(self.rows[0], self.file, 1)["motion"] == []
        )
        self.assertEqual(astra_export.read(d / "language.json")["vetoed"], [1])
        self.assertEqual(
            astra_export.read(d / "final.json")["events"][1]["blind"], [0, 1]
        )
        self.assertTrue(astra_export.read(d / "final.json")["qc"]["untimed_input"])
        astra_export.publish(self.root, self.out, freeze=True)
        report = astra_export.read(self.out / "summary.json")
        self.assertEqual(report["complete"], 1)
        self.assertEqual(report["usage"]["totalTokens"], 369)
        self.assertEqual(report["same_video_in_multiple_splits"], 1)
        self.assertEqual(report["counts"]["grammar_vetoes"], 1)
        self.assertEqual((self.out / "val.jsonl").read_bytes(), b"")
        self.assertIn("Bend both knees.", (self.out / "train.jsonl").read_text())
        self.assertNotIn(
            "Straighten both knees.", (self.out / "train.jsonl").read_text()
        )
        with gzip.open(self.out / "remaining.jsonl.gz") as f:
            self.assertEqual([json.loads(x)["id"] for x in f], self.ids[1:])

    def test_reject_unlogged_edits_or_missing_evidence(self):
        d = self.annotate()
        for key in ("watch", "flow", "language", "english", "subject"):
            path = d / (key + ".json")
            original = path.read_bytes()
            save(path, [] if key != "subject" else {})
            self.assertRaises(
                ValueError, astra_export.validate, d, self.root, self.sha, "train"
            )
            path.write_bytes(original)
        f = astra_export.read(d / "final.json")
        f["events"][1]["blind"] = []
        save(d / "final.json", f)
        self.assertRaises(
            ValueError, astra_export.validate, d, self.root, self.sha, "train"
        )

    def test_priority_honors_saved_work_and_exclusions(self):
        from types import SimpleNamespace

        args = SimpleNamespace(
            source=set(self.ids), root=self.root, out=self.out, prefer={self.ids[0]: 0}
        )
        save(self.out / "data" / self.ids[1] / "watch.json", [])
        save(self.out / "data" / self.ids[2] / "review.json", [])
        self.assertEqual(
            astra_batch.eligible(args, set(), set(), {}, set()), self.ids[::-1]
        )
        self.assertEqual(
            astra_batch.eligible(args, {self.ids[0]}, {self.ids[1]}, {}, set()),
            self.ids[2:],
        )

    def test_empty_export_before_first_completion(self):
        astra_export.publish(self.root, self.out, freeze=True)
        self.assertEqual(astra_export.read(self.out / "summary.json")["remaining"], 3)
        self.assertEqual((self.out / "captions.jsonl").read_bytes(), b"")
        self.assertTrue((self.out / "index.html").is_file())


if __name__ == "__main__":
    unittest.main()
