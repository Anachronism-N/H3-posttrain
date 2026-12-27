"""Synthetic end-to-end MS4.2 tests without media, model weights or service calls."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from .build import build, joint_layout
from .pilot_ms5 import windows
from .sampling import sample


class PortableBuild(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "example.npz"
        xy = np.full((81, 134, 2), [330., 400.], dtype=np.float32)
        xy[:, [2, 5, 8, 11]] = [[250, 400], [450, 400], [270, 610], [430, 610]]
        xy[:, 4, 1] = np.linspace(570, 210, 81)
        self.values = dict(id="example", split="train", schema="ms_fullvideo_pose2d_cache_v1",
                           frame_indices=np.arange(81), times=np.arange(81)/16, video_sha256="0"*64,
                           joint_layout=json.dumps(joint_layout()), xy=xy,
                           tracked=np.ones(81, bool), valid=np.ones((81,134), bool),
                           score=np.ones((81,134), np.float32))

    def test_schema_and_english(self):
        np.savez(self.path, **self.values)
        row = build(self.path)
        self.assertTrue(row["events"])
        self.assertEqual(len(row["english_events"]), len(row["events"])+len(row["extra"]))
        self.assertTrue(any("wrist rises" in e["text"] for e in row["english_events"]))

    def test_bad_clock(self):
        self.values["times"][15] += .5
        np.savez(self.path, **self.values)
        with self.assertRaises(ValueError):
            build(self.path)

    def test_pilot_window_and_sampling(self):
        item = dict(id="e1", ranges=[[1, 3]], text="Up", risk=False)
        self.assertEqual(windows(dict(events=[item],extra=[]))[0][:2], [0, 6])
        self.assertEqual(sample([item])["frames"][:5], [0, 1, 2, 3, 4])
