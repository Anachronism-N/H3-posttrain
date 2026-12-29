import unittest

from dance_pe.fast.metrics.parser import normalized
from dance_pe.fast.metrics.score import evaluate, metrics
from dance_pe.fast.metrics.skeleton import extremes


def calculate(rows, vis=1):
    ref = {
        "visibility": {"armYL": vis, "armYR": vis, "legsU": 1},
        "events": [
            {
                "ch": "armY",
                "side": "L",
                "sign": "up",
                "start": 0,
                "end": 10,
                "stable": True,
            },
            {
                "ch": "legs",
                "side": "U",
                "sign": "open",
                "start": 30,
                "end": 45,
                "stable": False,
            },
        ],
    }
    return metrics(
        evaluate({"caption": "lift and separate", "events": rows}, ref)["counts"]
    )


class MetricsTests(unittest.TestCase):
    def test_matching(self):
        a = [1, "armY", "L", "up", 1, "lift"]
        b = [2, "legs", "U", "open", 1, "separate"]
        self.assertEqual(calculate([a, b])["f1"], 1)
        self.assertEqual(calculate([a, b])["order"], 1)
        self.assertEqual(calculate([[3] + a[1:], b])["order"], 0)
        self.assertEqual(calculate([[1, "armY", "R"] + a[3:]])["limb"], 0)
        self.assertEqual(
            calculate([[1, "armY", "L", "down", 1, "lift"]])["direction"], 0
        )
        self.assertEqual(calculate([a, a])["precision"], 0.5)
        self.assertIsNone(calculate([a], 0.1)["precision"])
        self.assertEqual(calculate([a[:-2] + [2, "lift"]])["repeat"], 0)

    def test_reversal(self):
        self.assertEqual(extremes([0, 1, 2, 1, 0], 1.5), [(0, 2), (2, 4)])

    def test_unsupported(self):
        self.assertEqual(
            normalized({"events": [[1, "turn", "U", "na", 1, "turns"]]})[0][1], "other"
        )
