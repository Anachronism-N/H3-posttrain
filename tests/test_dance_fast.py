import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dance_pe.fast.features import features
from dance_pe.fast.generate import batch, generate, validate_caption


class FastTests(unittest.TestCase):
    def test_sampling_and_risk(self):
        pose = {
            "xy": np.ones((81, 14, 2)),
            "score": np.ones((81, 14)),
            "valid": np.ones((81, 14), bool),
        }
        raw = [
            {
                "text": "The right wrist rises.",
                "flags": ["weak_joint"],
                "score": 0.1,
                "f": [21, 29],
            }
        ]
        frames, hints = features(pose, raw, [])
        self.assertTrue(frames)
        self.assertTrue(all(n % 4 for n in frames))
        self.assertLessEqual(len(frames), 4)
        self.assertEqual(hints, [[21, 29, "Check wrist motion (uncertain)"]])

    def test_input_guards(self):
        for ids in [[], ["../x"], ["a", "a"]]:
            with self.assertRaises(ValueError):
                batch(ids, str, 1)
        with self.assertRaises(ValueError):
            validate_caption({"caption": ""})

    @patch("dance_pe.fast.generate.request")
    @patch("dance_pe.fast.generate.load")
    def test_single_pass(self, load, request):
        load.return_value = {"frames": [0, 80], "hints": []}
        request.return_value = {
            "result": {"caption": "Moves."},
            "usage": {"completion_tokens": 2},
        }
        result = generate(Path("fake"), "test", Path("cache"))
        self.assertEqual(result["caption"], "Moves.")
        request.assert_called_once()
