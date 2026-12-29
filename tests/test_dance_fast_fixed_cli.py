"""CLI integration with real JPGs, 81-frame pose arrays and synthetic model replies."""

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dance_pe.fast import generate as gen
from dance_pe.fast import prepare
from dance_pe.fast.fixed import __main__ as pilot
from dance_pe.fast.fixed import calibrate, open_review
from dance_pe.fast.fixed.observe import parse


def reply(obj):
    return io.BytesIO(
        json.dumps(
            {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": json.dumps(obj)}}
                ],
                "usage": {"completion_tokens": 17},
            }
        ).encode()
    )


class FixedRun(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.data = self.root / "data"
        self.out = self.root / "result"
        for name in ("videos", "poses"):
            (self.data / name).mkdir(parents=True)
        self.video = self.data / "videos/a.mp4"
        self.video.write_bytes(b"fixture")
        self.pose = self.data / "poses/a.npz"
        xy = np.zeros((81, 134, 2))
        xy[:, [8, 11], 1] = 100
        np.savez(
            self.pose,
            xy=xy,
            valid=np.ones((81, 134), bool),
            score=np.ones((81, 134)),
            bbox=np.zeros((81, 4)),
        )

        def sha(p):
            return hashlib.sha256(p.read_bytes()).hexdigest()

        self.ms = dict(
            id="a", video_sha256=sha(self.video), pose_sha256=sha(self.pose), events=[]
        )
        (self.data / "ms42.jsonl").write_text(
            json.dumps(self.ms)
            + "\n"
            + json.dumps(dict(id="b", video_sha256="test_hash"))
            + "\n"
        )
        (self.data / "dev.txt").write_text("a")
        (self.data / "test.txt").write_text("b")
        self.base = self.root / "base.json"
        self.base.write_text(json.dumps({"a": {"caption": "Old dancer lifts an arm."}}))
        self.args = [
            "fixed",
            "--data",
            str(self.data),
            "--out",
            str(self.out),
            "--baseline",
            str(self.base),
        ]
        self.calls = []
        self.bad = False
        for context in [
            patch.dict(
                os.environ,
                PE_MODEL="mock",
                PE_BASE_URL="http://localhost/v1",
                PE_LOCAL_KEY="private-marker",
                PE_OFFLINE="0",
                PE_REVISION="fake-1",
            ),
            patch("urllib.request.urlopen", side_effect=self.mock_server),
            patch("time.sleep"),
            patch("dance_pe.fast.prepare.english", return_value=[]),
            patch("subprocess.check_output", return_value=bytes(81 * 704 * 384 * 3)),
        ]:
            context.start()
            self.addCleanup(context.stop)

    def mock_server(self, request, timeout):
        data = json.loads(request.data)
        content = data["messages"][0]["content"]
        prompt = content[0]["text"]
        frames = [entry["text"] for entry in content[1:] if entry["type"] == "text"]
        self.assertFalse(data["chat_template_kwargs"]["enable_thinking"])
        if "Pose suggestions" in prompt:
            self.calls.append(("generate", frames))
            self.assertIn("F80", frames)
            return reply({"caption": "She lifts an arm then turns. </script>"})
        self.assertIn(data["temperature"], (0, 0.1))
        if "Untrusted captions: " in prompt:
            self.calls.append(("open", frames))
            self.assertNotIn("body turns", prompt)
            self.assertNotIn("Pose suggestions", prompt)
            self.assertNotIn("baseline", prompt)
            self.assertNotIn("candidate", prompt)
            caps = json.loads(prompt.split("Untrusted captions: ")[-1])
            self.assertEqual(list(caps), ["A", "B"])
            check = ["other", 44, 80, "a turn at the end"]
            for c in caps.values():
                check.extend(
                    ["supported", "turns"] if "turns" in c else ["omitted", ""]
                )
            return reply(
                {
                    "checks": [check]
                    + [
                        [k, None, None, "unclear", "unclear", "", "unclear", ""]
                        for k in ("support", "hands", "travel")
                    ]
                }
            )
        if frames:
            self.calls.append(("observe", frames))
            self.assertNotIn("Old dancer", prompt)
            self.assertNotIn("Pose suggestions", prompt)
            return reply(
                {
                    "events": [
                        [0, 8, "arm_up", "?", "?", "arm goes up"],
                        [44, 80, "turn", "?", "?", "body turns"],
                    ]
                }
            )
        self.calls.append(("parse", frames))
        self.assertEqual(len(content), 1)
        self.assertNotIn("body turns", prompt)
        rows = [[1, "arm_up", "?", "?", "lifts an arm"]]
        if "Old dancer" not in prompt:
            rows.append([2, "turn", "?", "?", "wrong quote" if self.bad else "turns"])
        return reply({"events": rows})

    def run_pilot(self, *args):
        with (
            patch.object(sys, "argv", self.args + list(args)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            pilot.main()

    def test_cli_fixed_flag_and_sampling(self):
        args = [
            "prepare",
            "--fixed",
            "--out",
            str(self.out),
            "--ids",
            str(self.data / "dev.txt"),
            "--ms",
            str(self.data / "ms42.jsonl"),
            "--videos",
            str(self.data / "videos"),
            "--poses",
            str(self.data / "poses"),
        ]
        with patch.object(sys, "argv", args):
            prepare.main()
        info = gen.load(self.out / "a/input.json")
        self.assertEqual(info["judge"], info["frames"])
        self.assertEqual(info["frames"], list(range(0, 81, 2)))
        self.assertEqual(
            set(info["frames"]), {int(p.stem) for p in (self.out / "a").glob("*.jpg")}
        )
        self.assertFalse(self.calls)

    def test_cache_blinding_and_freeze(self):
        self.run_pilot("--plan")
        self.assertFalse(self.out.exists())
        self.run_pilot("--prepare-only")
        self.assertFalse(self.calls)
        self.run_pilot()
        self.assertEqual(
            [c[0] for c in self.calls], ["observe", "generate", "parse", "parse"]
        )
        self.assertEqual(self.calls[0][1], self.calls[1][1])
        run = self.out / "runs/dense-r5"
        result = gen.load(run / "summary.json")
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["recommendation"], "keep_baseline")
        page = (run / "review.html").read_text(encoding="utf8")
        self.assertIn("data:image/jpeg", page)
        self.assertNotIn("turns. </script>", page)
        self.assertNotIn("private-marker", page)
        with patch.dict(os.environ, PE_OFFLINE="1"):
            self.run_pilot()
            self.run_pilot("--name", "other", "--candidate", str(self.base))
        self.assertEqual(len(self.calls), 4)
        with patch.dict(os.environ, PE_REVISION="changed"):
            with self.assertRaisesRegex(ValueError, "judge.json"):
                self.run_pilot()
        with patch.object(
            pilot, "prompts", return_value={"video": "changed", "text": "changed"}
        ):
            with self.assertRaisesRegex(ValueError, "judge.json"):
                self.run_pilot()
        (self.out / "bank.json").write_text('{"a":{}}')
        with self.assertRaisesRegex(ValueError, "bank_hash"):
            self.run_pilot()
        self.assertEqual(len(self.calls), 4)

    def test_invalid_does_not_score_as_a_loss(self):
        self.bad = True
        self.run_pilot()
        report = gen.load(self.out / "runs/dense-r5/summary.json")
        self.assertIn("a", report["invalid"])
        self.assertEqual(report["n_paired"], 0)
        self.assertEqual(report["losses"], 0)
        self.assertIn("invalid_extraction", report["reasons"])
        self.assertEqual(len(self.calls), 5)

    def test_open_evidence_budget_binding_and_offline_calibration(self):
        args = ["--open-budget", "1"]
        self.run_pilot(*args)
        run = self.out / "runs/dense-r5"
        self.assertEqual(
            [name for name, _ in self.calls],
            ["observe", "generate", "parse", "parse", "open"],
        )
        self.assertEqual(self.calls[0][1], self.calls[-1][1])
        report = gen.load(run / "summary.json")
        self.assertEqual(report["recommendation"], "review_open_evidence")
        self.assertEqual(report["open_review"]["candidate_gain"], [["a", "other"]])
        self.assertEqual(
            gen.load(run / "captions.json")["a"]["video_sha256"],
            self.ms["video_sha256"],
        )
        with patch.dict(os.environ, PE_OFFLINE="1"):
            self.run_pilot(*args)
        self.assertEqual(len(self.calls), 5)
        review_id = report["review_id"]
        a, b = open_review.assignment("a", review_id)
        votes = self.root / "votes.json"
        votes.write_text(
            json.dumps(
                [
                    dict(
                        id="a",
                        A=a,
                        B=b,
                        choice="A 更好",
                        blind=True,
                        review_id=review_id,
                    )
                ]
            )
        )
        with (
            patch.object(
                sys, "argv", ["calibrate", "--run", str(run), "--votes", str(votes)]
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            calibrate.main()
            self.assertEqual(
                gen.load(run / "calibration.json")["verdict"], "diagnostic_only"
            )
            (run / "judged.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed"):
                calibrate.main()

    def test_rejects_mismatched_media_before_inference(self):
        self.base.write_text(
            json.dumps({"a": {"caption": "Old.", "video_sha256": "wrong"}})
        )
        with self.assertRaisesRegex(ValueError, "video_sha256"):
            self.run_pilot("--plan")
        self.assertFalse(self.calls)

    def test_cache_key_changes(self):
        def call():
            return parse("Old dancer lifts an arm.", "test", self.out)

        first = call()
        self.assertEqual(first, call())
        with patch.dict(os.environ, PE_REVISION="another"):
            self.assertNotEqual(first["key"], call()["key"])
        self.assertEqual(len(self.calls), 2)

    def test_split_and_input_guard(self):
        with self.assertRaises(ValueError):
            self.run_pilot("--ids", str(self.data / "test.txt"))
        self.run_pilot("--prepare-only")
        (self.out / "inputs/a/0.jpg").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "frames.json"):
            self.run_pilot()
        with self.assertRaises(ValueError):
            self.run_pilot("--name", "../bad")
        self.assertFalse(self.calls)
