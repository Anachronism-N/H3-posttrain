"""Controlled motion edits, signal checks and exact alignment oracles. No assets or network."""

import itertools
import random
import unittest

import numpy as np

from dance_pe.fast.fixed.observe import decode
from dance_pe.fast.fixed.pose import corroborate, landmarks
from dance_pe.fast.fixed.report import compare
from dance_pe.fast.fixed.score import align, score
from dance_pe.fast.prepare import dense_frames


def visible(action, a, b, target="?", screen="?"):
    return dict(action=action, start=a, end=b, target=target, screen=screen)


def claim(action, phase=1, target="?", screen="?"):
    return dict(action=action, phase=phase, target=target, screen=screen)


def measure(v, t):
    return score(v, t, [{"status": "supported"} for _ in v])


class Alignment(unittest.TestCase):
    def test_temporal_vs_omission_vs_invention(self):
        v = [
            visible("leg_up", 64, 70),
            visible("feet_close", 70, 74),
            visible("turn", 74, 80),
        ]
        t = [claim("leg_up"), claim("feet_close", 2), claim("turn", 3)]
        self.assertEqual(measure(v, t)["f1"], 1)
        dropped = measure(v, t[1:])
        self.assertEqual(dropped["missing_actions"], [0])
        self.assertEqual(dropped["recall"], 2 / 3)
        self.assertEqual(dropped["pose_recall"], 2 / 3)
        wrong = measure(v, t[1:] + [claim("leg_up", 4)])
        self.assertEqual(wrong["order_loss"], 1)
        self.assertEqual(wrong["missing_actions"], [])
        self.assertLess(wrong["f1"], 1)
        invented = measure(v, t + [claim("jump", 4)])
        self.assertEqual(invented["precision"], 0.75)
        self.assertEqual(invented["extra_actions"], [3])

    def test_must_overlap_to_be_simultaneous(self):
        t = [claim("arm_up"), claim("leg_up")]
        v = [visible("leg_up", 0, 20), visible("arm_up", 16, 30)]
        self.assertEqual(measure(v, t)["f1"], 1)
        self.assertEqual(measure(v, t[::-1])["f1"], 1)
        v[1]["start"] = 20
        self.assertEqual(measure(v, t)["order_loss"], 1)
        self.assertEqual(measure(v, t[::-1])["order_loss"], 1)

    def test_repetitions_and_direction(self):
        v = [visible("step", 0, 10, "to_left"), visible("step", 20, 30, "to_right")]
        t = [claim("step", 1, "to_left"), claim("step", 2, "to_left")]
        self.assertEqual(measure(v, t)["spatial_loss"], 1)
        self.assertEqual(measure(v, t)["matches"], 1)
        self.assertEqual(measure(v, [claim("step")] * 3)["matches"], 1)
        self.assertEqual(measure(v, [claim("step"), claim("step", 2)])["matches"], 2)
        self.assertEqual(measure(v[:1], t)["precision"], 0.5)

    def test_coordinates_and_abstention(self):
        def parse(q, screen, target="?"):
            return decode({"events": [[1, "arm_up", target, screen, q]]}, caption=q)

        v = [visible("arm_up", 0, 8, "overhead", "left")]
        for q in ["the arm on screen-left rises", "the arm on the viewer's left rises"]:
            self.assertEqual(measure(v, parse(q, "left"))["detail_hits"], 1)
        self.assertEqual(
            measure(v, parse("her right arm rises", "right"))["spatial_loss"], 0
        )
        self.assertEqual(
            measure(v, parse("the arm on screen-right rises", "right"))["spatial_loss"],
            1,
        )
        path = parse("reaches toward screen-right", "right", "to_right")
        self.assertEqual(path[0]["screen"], "?")
        self.assertEqual(path[0]["target"], "to_right")
        self.assertEqual(measure(v, path)["spatial_loss"], 0)
        self.assertEqual(
            measure(v, parse("the arm on screen-left rises", "left", "to_left"))[
                "detail_hits"
            ],
            1,
        )
        self.assertEqual(measure(v, [claim("arm_up", target="hip")])["spatial_loss"], 1)

    def test_invalid_extraction(self):
        for row in [
            [0, 3, "step", "?", "?", "step"],
            [0, 0, "step", "?", "?", "step"],
            [0, 8, "???", "?", "?", "step"],
            [0, 8, "step", "?", "?", ""],
        ]:
            with self.assertRaises(ValueError):
                decode({"events": [row]}, frames=[0, 8])
        with self.assertRaises(ValueError):
            decode({"events": [[1, "step", "?", "?", "not in text"]]}, caption="a step")
        with self.assertRaises(ValueError):
            decode(
                {
                    "events": [
                        [2, "step", "?", "?", "step"],
                        [1, "turn", "?", "?", "turn"],
                    ]
                },
                caption="step turn",
            )
        with self.assertRaises(ValueError):
            decode({"events": [[0, 8, "step", "?", "?", "step"]] * 2}, frames=[0, 8])
        self.assertIsNone(measure([], [])["f1"])
        self.assertEqual(measure([visible("turn", 0, 8)], [])["f1"], 0)
        self.assertIsNone(measure([visible("other", 0, 8)], [claim("other")])["f1"])

    def test_small_exhaustive_oracle(self):
        rng = random.Random(29)
        for _ in range(80):
            v = [
                visible(rng.choice(["turn", "step"]), t, t + rng.randrange(1, 6))
                for t in sorted(rng.sample(range(12), 4))
            ]
            t = [
                claim(rng.choice(["turn", "step"]), ph)
                for ph in sorted(rng.choices(range(1, 4), k=4))
            ]
            maximum = 0
            for rows in itertools.product(range(-1, 4), repeat=4):
                pairs = [(i, j) for j, i in enumerate(rows) if i >= 0]
                if len(set(i for i, j in pairs)) < len(pairs) or len(pairs) <= maximum:
                    continue
                if any(v[i]["action"] != t[j]["action"] for i, j in pairs):
                    continue
                if all(
                    v[i]["end"] > v[k]["start"] or t[j]["phase"] < t[h]["phase"]
                    for (i, j), (k, h) in itertools.permutations(pairs, 2)
                ):
                    maximum = len(pairs)
            self.assertEqual(len(align(v, t)), maximum)

    def test_paired_policy_and_missing(self):
        v = [visible("turn", 0, 10), visible("leg_down", 12, 30)]
        a = measure(v, [claim("turn")])
        b = measure(v, [claim("turn"), claim("leg_down", 2)])
        rows = {str(i): dict(baseline=a, candidate=b) for i in range(20)}
        self.assertEqual(compare(rows)["recommendation"], "review_candidate")
        rows["0"]["candidate"] = {**b, "invalid": "bad output"}
        self.assertEqual(compare(rows)["recommendation"], "keep_baseline")
        self.assertEqual(compare(rows)["n_paired"], 19)
        rows = {"x": dict(baseline=measure([], []), candidate=measure([], []))}
        self.assertIsNone(compare(rows)["ci95"])


class Pose(unittest.TestCase):
    def test_endpoint_and_occlusion(self):
        x = np.zeros((81, 14, 2))
        x[:, [2, 5], 1] = 200
        x[:, [8, 11], 1] = 300
        x[:, 0, 1] = 160
        x[:, 4, 1] = np.interp(np.arange(81), [0, 16, 24, 80], [265, 100, 100, 265])
        x[:, 7, 1] = 260
        p = dict(xy=x, score=np.ones((81, 14)), valid=np.ones((81, 14), bool))
        v = [
            visible("arm_up", 0, 18, "overhead"),
            visible("arm_up", 0, 18, "overhead", "both"),
            visible("turn", 24, 40),
        ]
        evidence = corroborate(p, {"events": []}, v)
        self.assertEqual(
            [r["status"] for r in evidence],
            ["supported", "unconfirmed", "not_measured"],
        )
        inventory = landmarks(p, {"events": []})
        self.assertIn("arm_up", inventory)
        result = score([v[2]], [claim("turn")], [evidence[2]], inventory)
        self.assertIn("arm_up", result["missed_pose"])
        self.assertEqual(result["f1"], 1)
        x[:, 7, 1] = 100
        x[:, 4, 1] += 80
        self.assertEqual(corroborate(p, {"events": []}, v)[0]["status"], "unconfirmed")
        p["valid"][:, 4] = False
        self.assertEqual(corroborate(p, {"events": []}, v)[0]["status"], "unconfirmed")

    def test_8fps_floor_and_budget(self):
        self.assertEqual(dense_frames([]), list(range(0, 81, 2)))
        frames = dense_frames([73, 53, 3, 5, 7, 9, 21, 23, 25, 40])
        self.assertEqual(len(frames), 48)
        self.assertEqual(max(np.diff(frames)), 2)
        self.assertIn(73, frames)
        self.assertNotIn(25, frames)
