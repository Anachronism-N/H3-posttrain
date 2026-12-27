import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dance_pe import rsi_candidates as candidate, rsi_trial


class CandidateCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.e = dict(f=[10, 12], text="Raise the screen-left hand.")
        self.r = dict(id="dance1", video_sha256="v", pose_sha256="p",
                      fps=16, case=1, events=[self.e])
        self.xy = np.full((81, 134, 2), np.nan)

    def test_plain_shard_and_duplicate_ids(self):
        path = self.root / "batch.jsonl"
        row = self.r.copy()
        del row["case"]
        rsi_trial.dump(path, [row])
        self.assertEqual(candidate.cohort(path), {"dance1": self.r})
        rsi_trial.dump(path, [row, row])
        with self.assertRaises(ValueError):
            candidate.cohort(path)

    def test_optional_audit_and_mismatch(self):
        def select(previous, audit, raw):
            return list(candidate.targets(self.r, previous, [raw],
                                          [self.e["text"]], self.xy, audit))
        self.assertEqual(select(self.r, set(), self.e), [])
        self.assertEqual(len(select(self.r, {(1, 10)}, self.e)), 1)
        with self.assertRaises(ValueError):
            select(dict(self.r, pose_sha256="new"), set(), self.e)
        with self.assertRaises(ValueError):
            select(self.r, set(), dict(self.e, f=[11, 12]))

    def test_pair_to_ballot(self):
        out = self.root / "trial"
        folder = self.root / "data" / self.r["id"]
        rsi_trial.dump(self.root / "captions.jsonl", [self.r])
        fix = dict(decision="fix", old="Raise", new="Lower", reason="Downward")
        jobs = list(candidate.targets(self.r, self.r, [self.e],
                                      [self.e["text"]], self.xy, {(1, 10)}))
        with patch.object(candidate.verify_phases, "observe", return_value={}), \
                patch.object(candidate.verify_phases, "revise", return_value=fix):
            candidate.produce(folder, self.r, [], jobs)
        pair = json.loads((folder / "pair10.json").read_text())
        self.assertEqual(pair["fix"], fix)
        rsi_trial.prepare(self.root, out)
        ballot, = rsi_trial.read(out / "ballot.jsonl")
        self.assertEqual(set(ballot["ab"]), {self.e["text"], "Lower the screen-left hand."})
        self.assertNotIn("flip", ballot)

    def test_published_aggregate_matches_frozen_policy(self):
        root = Path(__file__).resolve().parents[1] / "experiments/dance_pe/pe33"
        summary = json.loads((root / "summary.json").read_text())
        frozen = json.loads((root / "frozen.json").read_text())
        self.assertEqual(summary["history"], frozen["agent"])
        self.assertEqual(len(frozen["random"]), 100)
        self.assertEqual(summary["pairs"]["test"]["evolved"]["n"], 24)
        self.assertEqual(summary["skill"]["test"]["deployed"]["n"], 40)
        self.assertFalse(any(r["accepted"] for r in summary["skill"]["lock"]["history"]))
