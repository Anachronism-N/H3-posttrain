"""Faithfulness probes, blind reviewer bindings and low-cost audit regressions."""

import copy
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from dance_pe.fast.fixed import attributes, calibrate, open_review, signals, stress
from dance_pe.fast.fixed.observe import MAX_EVENTS, decode, prompts
from dance_pe.fast.fixed.report import compare
from dance_pe.fast.fixed.score import score, screen


def video(*actions):
    return [
        dict(action=act, target="?", screen="?", start=i * 6, end=i * 6 + 6)
        for i, act in enumerate(actions)
    ]


def claims(*actions):
    return [
        dict(phase=i + 1, action=act, target="?", screen="?")
        for i, act in enumerate(actions)
    ]


def row(v, t, caption="Dance."):
    return dict(
        **score(v, t, [{"status": "supported"}] * len(v)), events=t, caption=caption
    )


def pair(v, a, b):
    return dict(baseline=row(v, a), candidate=row(v, b))


class AttributeMetrics(unittest.TestCase):
    def test_order_is_scored_before_timing_and_spatial_filtering(self):
        v = video("leg_up", "feet_close", "turn")
        t = claims("feet_close", "turn", "leg_up")
        a = row(v, t)
        self.assertEqual(a["f1"], 2 / 3)
        self.assertEqual(a["attributes"]["concept_f1"], 1)
        self.assertEqual(a["attributes"]["order_accuracy"], 1 / 3)
        self.assertEqual(a["attributes"]["order_refs"], 3)
        self.assertIsNone(a["attributes"]["direction_accuracy"])
        t[1]["phase"] = 1
        self.assertEqual(attributes.components(v, t)["order_accuracy"], 0)
        v[0]["end"] = 10
        self.assertEqual(attributes.components(v, t)["order_refs"], 2)

    def test_direction_missing_wrong_and_repeated(self):
        v = video("travel", "step", "turn")
        v[0]["target"] = "to_right"
        v[1]["screen"] = "left"
        v[2]["target"] = "profile"
        t = claims("travel", "step", "turn")
        a = attributes.components(v, t)
        self.assertEqual(a["direction_refs"], 1)
        self.assertEqual(a["direction_hits"], 0)
        self.assertEqual(a["direction_known"], 0)
        t[0]["target"] = "to_left"
        a = row(v, t)
        self.assertEqual(a["attributes"]["direction_known"], 1)
        self.assertEqual(a["attributes"]["direction_accuracy"], 0)
        self.assertEqual(a["spatial_loss"], 1)
        t[0]["target"] = "to_right"
        self.assertEqual(attributes.components(v, t)["direction_accuracy"], 1)
        for u in (t[1:], t + [dict(t[0], phase=4)]):
            m = attributes.components(v, u)
            self.assertIsNone(m["direction_accuracy"])
            self.assertEqual(m["direction_coverage"], 0)
            self.assertEqual(m["direction_recall"], 0)
            self.assertEqual(m["order_accuracy"], 1)
            self.assertEqual(m["order_coverage"], 1 / 3)
        m = attributes.components(v + [v[0]], t)
        self.assertEqual(m["direction_possible"], 0)
        self.assertIsNone(m["direction_recall"])

    def test_aggregate_counts_and_independent_hand_detail(self):
        v = video("travel", "step", "other")
        v[0]["target"] = "to_left"
        v2 = video("step", "turn", "leg_up")
        a = attributes.components(v, claims("step", "other"))
        b = attributes.components(v2, claims("turn", "leg_up", "step"))
        avg = attributes.summarize([a, b])
        self.assertEqual(avg["concept_f1"], 8 / 9)
        self.assertEqual(avg["order_recall"], 1 / 4)
        self.assertIsNone(
            attributes.components(video("other"), claims("turn"))["concept_f1"]
        )
        self.assertEqual(
            row(v, claims("step"))["f1"], row(v, claims("step", "other"))["f1"]
        )

    def test_reference_omission_guard_in_both_directions(self):
        v = video("leg_up", "feet_close")
        p = pair(
            v, claims("leg_up", "feet_close", "turn"), claims("leg_up", "feet_close")
        )
        self.assertEqual(p["baseline"]["f1"], 0.8)
        self.assertEqual(p["candidate"]["f1"], 1)
        self.assertEqual(screen(p), "uncertain")
        self.assertEqual(
            screen(dict(baseline=p["candidate"], candidate=p["baseline"])), "uncertain"
        )
        s = compare({str(k): p for k in range(20)})
        self.assertEqual(s["wins"], 20)
        self.assertEqual(s["screen_counts"], {"uncertain": 20})
        self.assertIn("no_lead_after_abstention", s["reasons"])
        self.assertEqual(s["recommendation"], "keep_baseline")
        # Direction or order mistakes cannot disappear under this check.
        self.assertEqual(
            screen(
                pair(v, claims("feet_close", "leg_up"), claims("leg_up", "feet_close"))
            ),
            "candidate",
        )

    def test_stress_controls(self):
        v = video("leg_up", "feet_close", "turn", "travel")
        v[-1]["target"] = "to_left"
        probes = stress.run([v, [], video("other")])["comparisons"]
        self.assertEqual(
            probes["direction_erased"]["direction_recall"], {"baseline": 1}
        )
        self.assertEqual(probes["untyped_detail"]["f1"], {"tie": 1})
        self.assertEqual(probes["insertion"]["screen"], {"uncertain": 1})
        self.assertEqual(probes["reference_omission"]["f1"], {"candidate": 1})
        self.assertEqual(probes["order_swap"]["concept_f1"], {"tie": 1})
        self.assertEqual(probes["order_swap"]["order_recall"], {"baseline": 1})

    def test_whole_body_and_budget(self):
        text = "The dancer glides toward the viewer’s left"
        event = decode(
            {"events": [[1, "travel", "to_left", "left", text]]}, caption=text
        )[0]
        self.assertEqual((event["target"], event["screen"]), ("to_left", "?"))
        for prompt in prompts().values():
            self.assertIn(f"up to {MAX_EVENTS} arrays", prompt)
        events = [[i + 1, "step", "?", "?", "step"] for i in range(MAX_EVENTS)]
        self.assertEqual(len(decode({"events": events}, caption="step")), MAX_EVENTS)
        with self.assertRaises(ValueError):
            decode({"events": events + events[:1]}, caption="step")


class OpenEvidence(unittest.TestCase):
    def setUp(self):
        self.caps = {"candidate": "She closes one fist.", "baseline": "She turns."}
        self.output = {
            "checks": [
                [
                    "hands",
                    0,
                    8,
                    "hand closes",
                    "supported",
                    "closes one fist",
                    "omitted",
                    "",
                ]
            ]
            + [
                [k, None, None, "unclear", "unclear", "", "unclear", ""]
                for k in ("travel", "support", "other")
            ]
        }

    def test_blind_mapping(self):
        a = open_review.validate(self.output, [0, 8], self.caps)
        self.assertEqual(a["hands"]["candidate"]["status"], "supported")
        report = open_review.summarize({"a": {"checks": a}, "b": {"invalid": "x"}})
        self.assertEqual(report["candidate_gain"], [["a", "hands"]])
        self.assertEqual(report["observed"]["travel"], 0)
        self.assertEqual(report["invalid"], ["b"])
        for i, x in (
            (0, "travel"),
            (1, 1),
            (2, 0),
            (3, "unclear"),
            (4, "yes"),
            (5, "turns"),
            (7, "word"),
        ):
            bad = copy.deepcopy(self.output)
            bad["checks"][0][i] = x
            with self.assertRaises(ValueError):
                open_review.validate(bad, [0, 8], self.caps)
        self.output["checks"][2][4] = "omitted"
        with self.assertRaises(ValueError):
            open_review.validate(self.output, [0, 8], self.caps)

    def test_budget_and_swap_symmetry(self):
        bank = {str(i): dict(events=video("step")) for i in range(20)}
        results = {k: pair(video("step"), claims("step"), claims("step")) for k in bank}
        _tags, picks = open_review.route(results, bank, 4)
        self.assertEqual(
            list(picks.values()), ["sentinel", "hands", "support", "travel"]
        )
        self.assertFalse(open_review.route(results, bank, 0)[1])
        ids = [k for k in bank if k != next(iter(picks))]
        for k, word in zip(ids[:3], ("fist", "heel", "glides"), strict=True):
            results[k]["baseline"]["caption"] = word
        t, p = open_review.route(results, bank, 4)
        self.assertEqual(list(p)[1:], ids[:3])
        swapped = {
            k: dict(baseline=v["candidate"], candidate=v["baseline"])
            for k, v in results.items()
        }
        self.assertEqual((t, p), open_review.route(swapped, bank, 4))

    def test_force_claims_are_not_grounded_by_a_pose(self):
        self.output["checks"][2] = [
            "support",
            0,
            8,
            "Her weight is fully on one foot",
            "supported",
            "closes one fist",
            "omitted",
            "",
        ]
        checks = open_review.validate(self.output, [0, 8], self.caps)
        self.assertEqual(checks["support"]["candidate"]["status"], "unclear")
        self.assertEqual(checks["support"]["baseline"]["status"], "unclear")
        self.assertEqual(
            open_review.summarize({"a": {"checks": checks}})["observed"]["support"], 0
        )

    def test_native_hand_panels_reuse_and_video_hash(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            path = folder / "raw.mp4"
            path.write_bytes(b"fixture")
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            Image.new("RGB", (384, 704), "blue").save(folder / "2.jpg")
            crops = [[2, 80, 100, 50], [2, 320, 240, 50]]
            source = Image.new("RGB", (704, 1280), "red").tobytes()
            with patch("subprocess.check_output", return_value=source) as mock:
                with self.assertRaises(ValueError):
                    open_review.panels(folder, path, "mismatch", crops)
                first = open_review.cached_panels(
                    folder, "clip", folder, path, sha, crops
                )
                self.assertEqual(set(first), {2})
                image = Image.open(io.BytesIO(first[2]))
                self.assertEqual(image.size, (608, 704))
                self.assertGreater(image.getpixel((100, 150))[2], 240)
                for y in (200, 400):
                    self.assertGreater(image.getpixel((500, y))[0], 240)
                self.assertEqual(
                    first,
                    open_review.cached_panels(folder, "clip", folder, path, sha, crops),
                )
                mock.assert_called_once()
                self.assertEqual(open_review.panels(folder, path, sha, []), {})

    def test_pose_proxies_are_distinct_and_allow_abstention(self):
        xy = np.zeros((81, 134, 2))
        xy[:, [2, 5], 1] = 100
        xy[:, [8, 11], 1] = 300
        xy[:, [10, 13], 1] = 500
        good = np.ones((81, 134), bool)
        pose = dict(xy=xy, valid=good, score=good.astype(float))
        frames = list(range(0, 81, 2))
        self.assertFalse(signals.cues(pose, frames))
        x = np.minimum(np.arange(81), 20) * 8
        xy[:, :, 0] += x[:, None]
        self.assertIn("travel", signals.cues(pose, frames))
        self.assertNotIn("support", signals.cues(pose, frames))
        xy[:, [10, 13], 0] -= x[:, None]
        self.assertIn("support", signals.cues(pose, frames))
        xy[:, [97, 101, 105, 109], 1] = 20
        xy[:, [100, 104, 108, 112], 1] = np.where(x > 70, 50, 20)[:, None]
        self.assertIn("hands", signals.cues(pose, frames))
        good[:, 92:] = False
        self.assertNotIn("crops", signals.cues(pose, frames))
        good[:] = False
        self.assertEqual(signals.cues(pose, frames), {})


class Calibration(unittest.TestCase):
    def setUp(self):
        v = video("step", "turn")
        t = claims("step", "turn")
        self.results = {}
        self.votes = []
        for i in range(20):
            k = str(i)
            self.results[k] = pair(v, t[:1], t) if i % 2 else pair(v, t, t[:1])
            a, b = open_review.assignment(k, "run")
            winner = "candidate" if i % 2 else "baseline"
            self.votes.append(
                dict(
                    id=k,
                    review_id="run",
                    blind=True,
                    A=a,
                    B=b,
                    choice="A 更好" if winner == a else "B 更好",
                )
            )

    def test_blind_votes_and_abstentions(self):
        def report():
            return calibrate.assess(self.results, self.votes, "run")

        r = report()
        self.assertEqual(r["verdict"], "screen_only")
        self.assertEqual(r["metrics"]["screen"]["correct"], 20)
        self.assertEqual(r["metrics"]["direction_recall"]["calls"], 0)
        self.votes[1]["blind"] = False
        self.votes[2]["choice"] = "相当"
        self.votes[3].pop("choice")
        self.assertEqual(report()["verdict"], "diagnostic_only")
        self.assertEqual(report()["decisive"], 17)
        for k in list(self.results)[4:]:
            self.results[k]["candidate"] = self.results[k]["baseline"]
        self.assertLess(report()["metrics"]["screen"]["coverage"], 0.1)
        for v in self.votes:
            v["choice"] = "无法判断"
        self.assertIsNone(report()["metrics"]["screen"]["ci95"])

    def test_one_sided_votes_and_stale_data(self):
        for v in self.votes:
            v["choice"] = "A 更好" if v["A"] == "candidate" else "B 更好"
        self.assertIn(
            "no_gain_over_constant_choice",
            calibrate.assess(self.results, self.votes, "run")["reasons"],
        )
        for bad in (
            self.votes[:-1],
            self.votes[:-1] + self.votes[:1],
            [dict(self.votes[0], A=self.votes[0]["B"])] + self.votes[1:],
            [dict(self.votes[0], review_id="elsewhere")] + self.votes[1:],
        ):
            with self.assertRaises(ValueError):
                calibrate.assess(self.results, bad, "run")
