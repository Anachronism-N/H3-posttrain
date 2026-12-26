import io
import json
import os
import tarfile
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from dance_pe import astra as a
from dance_pe import astra_batch as runner
from dance_pe import astra_client as api
from dance_pe import astra_media as media
from dance_pe.model import save


def limits(used=40):
    return {
        "ordinaryUsageAllowed": True,
        "accountId": "example",
        "rateLimitsByLimitId": {
            "codex": {
                "limitId": "codex",
                "primary": {
                    "usedPercent": used,
                    "windowDurationMins": 10080,
                    "resetsAt": 12345,
                },
            }
        },
    }


class Budget(unittest.TestCase):
    def test_week_is_identified_by_duration(self):
        s = limits()
        bucket = s["rateLimitsByLimitId"]["codex"]
        bucket["secondary"] = bucket["primary"]
        bucket["primary"] = {
            "usedPercent": 70,
            "windowDurationMins": 300,
            "resetsAt": 999,
        }
        self.assertEqual(api.weekly(s), (40, 12345, "example"))
        bucket["primary"]["usedPercent"] = 100
        self.assertRaises(api.StopBatch, api.weekly, s)

    def test_unavailable_is_not_zero(self):
        for v in (None, False):
            self.assertRaises(
                api.StopBatch, api.weekly, dict(limits(), ordinaryUsageAllowed=v)
            )
        for percent in (-1, 101, None, False, "4", float("nan")):
            self.assertRaises(api.StopBatch, api.weekly, limits(percent))
        for s in (None, {}, {"ordinaryUsageAllowed": True}):
            self.assertRaises(api.StopBatch, api.weekly, s)
        s = limits()
        s["rateLimitsByLimitId"]["codex"]["primary"]["windowDurationMins"] = 300
        self.assertRaises(api.StopBatch, api.weekly, s)

    def test_tail(self):
        self.assertEqual(
            [runner.cap(10, n, 95) for n in (80, 91, 93, 94, 95, 96)],
            [10, 6, 3, 1, 0, 0],
        )

    def test_clock_and_manual_stop(self):
        with TemporaryDirectory() as name:
            out = Path(name)
            self.assertRaises(api.StopBatch, runner.Budget(out, 0, 95).refresh)
            (out / "STOP").touch()
            self.assertRaises(
                api.StopBatch, runner.Budget(out, time.time() + 120, 95).refresh
            )

    def test_rolling_read_and_reserve(self):
        with TemporaryDirectory() as name:
            b = runner.Budget(Path(name), time.time() + 120, 95)
            b.client = Mock()
            b.client.limits.side_effect = [
                (92, 100, "x"),
                (90, 100, "x"),
                (95, 100, "x"),
            ]
            self.assertEqual(b.refresh(), 92)
            self.assertEqual(b.refresh(force=True), 92)
            self.assertRaises(api.StopBatch, b.refresh, True)
            b.close()

    def test_no_account_switch_or_reset(self):
        for second in [(1, 100, "y"), (0, 222, "x")]:
            with TemporaryDirectory() as name:
                b = runner.Budget(Path(name), time.time() + 120, 95)
                b.client = Mock()
                b.client.limits.side_effect = [(20, 100, "x"), second]
                b.refresh()
                self.assertRaises(api.StopBatch, b.refresh, True)


class StreamTimeout(unittest.TestCase):
    def test_initial_wait_and_liveness(self):
        self.assertEqual(api.read_deadline(20, 1200, 20, True), 620)
        self.assertEqual(api.read_deadline(20, 1200, 590, True), 770)
        self.assertEqual(api.read_deadline(20, 1200, 1180, True), 1220)
        self.assertEqual(api.read_deadline(20, 1200, 20, False), 230)
        self.assertEqual(api.read_deadline(20, 30, 31, True), 50)

    def test_progress_is_data_free(self):
        import queue

        c = api.Client.__new__(api.Client)
        c.progress_at = 0
        c.messages = queue.Queue()
        c.proc = Mock()
        c.proc.stdout = [
            json.dumps(
                {
                    "method": "item/agentMessage/delta",
                    "params": {"threadId": "clip", "delta": "not kept"},
                }
            )
            for _ in range(4)
        ]
        with patch.object(api.time, "monotonic", side_effect=[50, 51, 60, 61]):
            c._drain()
        for _ in range(2):
            self.assertEqual(
                c.messages.get_nowait(),
                {"method": "motion/progress", "params": {"threadId": "clip"}},
            )
        self.assertIsNone(c.messages.get_nowait())


class Evidence(unittest.TestCase):
    def test_english_only_and_inclusive_boundaries(self):
        def seq(indices):
            return a.parse_events(
                {
                    "events": [
                        {"start": i, "text": "Tilt the head.", "unclear": ""}
                        for i in indices
                    ]
                }
            )

        self.assertEqual(
            [e["f"] for e in seq([0, 1, 52, 80])], [[0, 0], [1, 51], [52, 79], [80, 80]]
        )
        for bad in ([], [1], [0, 0], [0, 5, 4], [0, 81], [0, -3]):
            self.assertRaises(ValueError, seq, bad)
        self.assertRaises(
            ValueError,
            a.parse_events,
            {"events": [{"start": 0, "text": "手在头顶。", "unclear": ""}]},
        )

    def test_all_rgb_frames_exactly_once(self):
        calls = []

        class Trace:
            def __getitem__(self, i):
                calls.append(i)
                return Image.new("RGB", (32, 60), (i, i, i))

        images = a.cards(Trace(), width=96)
        self.assertEqual(len(images), 9)
        self.assertEqual(calls, list(range(81)))

    def test_turn_is_not_a_side_swap(self):
        xy = np.zeros((81, 134, 2))
        xy[:, 2, 0] = 200
        xy[:, 5, 0] = 410
        xy[:, 4, 0] = 470
        ms = [{"f": [0, 4], "text": "The right wrist rises.", "flags": []}]
        self.assertIn("screen-left wrist", a.screen_ms(ms, xy)[0][2])
        xy[2, 2, 0] = 550
        self.assertIn("unassigned wrist", a.screen_ms(ms, xy)[0][2])
        xy[2, 2, 0] = np.nan
        self.assertIn("unassigned wrist", a.screen_ms(ms, xy)[0][2])

    def test_clipped_hand_not_inferred(self):
        xy = np.full((81, 134, 2), np.nan)
        xy[2, 4] = [100, 200]
        self.assertEqual(
            a.closeups(None, xy, [{"f": [1, 3], "text": "Draw the hands together."}]),
            ([], []),
        )

    def test_veto_side_new_digits_and_order(self):
        names = [
            "Raise the screen-left hand.",
            "Lift the arms.",
            "Bend, then rise.",
            "Dip head.",
        ]
        bad = [
            "Raise the screen-right hand.",
            "Lift the arms with thumbs up.",
            "Rise, then bend.",
            "Dip the head.",
        ]
        response = {
            "changes": [{"index": i, "text": t} for i, t in enumerate(bad)],
            "review_indices": [0],
        }
        with (
            TemporaryDirectory() as name,
            patch.object(api, "cached", return_value=(response, "key")),
        ):
            d = Path(name)
            values, flagged, _key = a.language(
                d, [{"f": [i, i], "text": t} for i, t in enumerate(names)], None
            )
            self.assertEqual(values, names[:3] + [bad[-1]])
            self.assertEqual(flagged, {0})
            self.assertEqual(
                json.loads((d / "language.json").read_text())["vetoed"], [0, 1, 2]
            )

    def test_cache_binds_prompt_images_and_model(self):
        with TemporaryDirectory() as name, patch.dict(os.environ, {"PE_OFFLINE": "0"}):
            infer = Mock(
                return_value={"answer": {}, "model": api.MODEL, "effort": api.EFFORT}
            )
            args = (Path(name), "watch", "prompt", [b"a"], {}, infer)
            _, key = api.cached(*args)
            self.assertEqual(api.cached(*args)[1], key)
            self.assertEqual(infer.call_count, 1)
            with patch.dict(os.environ, {"PE_OFFLINE": "1"}):
                self.assertRaises(
                    api.StopBatch,
                    api.cached,
                    Path(name),
                    "watch",
                    "prompt",
                    [b"b"],
                    {},
                    infer,
                )
                self.assertRaises(
                    api.StopBatch,
                    api.cached,
                    Path(name),
                    "watch",
                    "different",
                    [b"a"],
                    {},
                    infer,
                )
                save(
                    Path(name) / "calls" / key,
                    {"sha256": "corrupted", "model": api.MODEL, "effort": "high"},
                )
                self.assertRaises(ValueError, api.cached, *args)

    def test_pax_tar_ranges(self):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w") as archive:
            for name in (
                "abcdefghijklmnop.mp4",
                "../../abcdefghijklmnop.mp4",
                "abcdefghijklmnop.wav",
            ):
                member = tarfile.TarInfo(name)
                member.size = 6
                archive.addfile(member, io.BytesIO(b"sample"))
        blob = data.getvalue()
        self.assertEqual(list(media.headers(blob, 0)), [("abcdefghijklmnop", 512, 6)])
        self.assertFalse(list(media.headers(blob, 13)))
        self.assertFalse(list(media.headers(blob[:201], 0)))


if __name__ == "__main__":
    unittest.main()
