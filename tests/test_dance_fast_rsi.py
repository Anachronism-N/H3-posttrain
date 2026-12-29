import unittest

from dance_pe.fast.judge import validate
from dance_pe.fast.rsi import accept, compare


class RSITests(unittest.TestCase):
    def test_acceptance_guards(self):
        parent = {"total": 3, "dims": [3, 3, 3, 3, 3, 3], "tokens": 100, "major": 2}
        new = {**parent, "total": 3.1}
        self.assertTrue(accept(parent, new))
        for change in [
            {"total": 3.04},
            {"major": 3},
            {"tokens": 116},
            {"dims": [3, 2, 4, 5, 5, 5]},
        ]:
            self.assertFalse(accept(parent, {**new, **change}))

    def test_evidence(self):
        validate({"scores": [4] * 6, "errors": []})
        with self.assertRaises(ValueError):
            validate({"scores": [4] * 6, "errors": [{"frames": [25, 12]}]})

    def test_paired(self):
        with self.assertRaises(ValueError):
            compare({"a": {}}, {"b": {}})
