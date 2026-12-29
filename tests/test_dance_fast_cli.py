"""Exercise the complete CLI without network, GPU or private assets."""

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

from dance_pe.fast import generate, judge, rsi
from dance_pe.fast.metrics import __main__ as metrics


class PipelineTest(unittest.TestCase):
    def response(self, req, timeout):
        body = json.loads(req.data)
        content = body["messages"][0]["content"]
        prompt = content[0]["text"]
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        if "Candidate caption:" in prompt:
            self.assertNotIn("Pose suggestions", prompt)
            self.assertEqual(len(content), 65)
            result = {"scores": [4] * 6, "errors": []}
        elif "Pose suggestions" in prompt:
            self.assertEqual(len(content), 43)
            result = {"caption": "Both arms lift."}
        else:
            self.assertEqual(len(content), 1)
            result = {"events": [[1, "armY", "B", "up", 1, "Both arms lift"]]}
        reply = {
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(result)}}
            ],
            "usage": {"completion_tokens": 10},
        }
        return io.BytesIO(json.dumps(reply).encode())

    @patch.dict(
        os.environ,
        {"PE_BASE_URL": "http://localhost/v1", "PE_MODEL": "mock", "PE_OFFLINE": "0"},
    )
    def test_cli(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch("urllib.request.urlopen", side_effect=self.response) as server,
        ):
            d = Path(root)
            ids = d / "ids"
            ids.write_text("a")
            (d / "test").write_text("b")
            for s in ["a", "b"]:
                folder = d / s
                folder.mkdir()
                (folder / "input.json").write_text(
                    json.dumps(
                        {
                            "id": s,
                            "video_sha256": s,
                            "frames": list(range(0, 81, 4)),
                            "judge": list(range(32)),
                            "hints": [],
                        }
                    )
                )
                for n in range(81):
                    (folder / f"{n}.jpg").write_bytes(s.encode())
            xy = np.zeros((81, 14, 2))
            xy[:, 8:14, 1] = 100
            np.savez(
                d / "a.npz",
                xy=xy,
                valid=np.ones((81, 14), bool),
                score=np.ones((81, 14)),
            )
            (d / "ms").write_text(
                json.dumps(
                    {
                        "id": "a",
                        "events": [],
                        "pose_sha256": hashlib.sha256(
                            (d / "a.npz").read_bytes()
                        ).hexdigest(),
                    }
                )
            )
            base = ["test", "--ids", str(ids), "--out", root]
            inputs = base + ["--inputs", root]
            caps = ["--captions", str(d / "captions.json")]
            for module, argv in [
                (generate, inputs),
                (judge, inputs + caps),
                (rsi, inputs + ["--test-ids", str(d / "test")]),
                (metrics, base + caps + ["--poses", root, "--ms", str(d / "ms")]),
            ]:
                with patch.object(sys, "argv", argv):
                    module.main()
            self.assertEqual(generate.load(d / "summary.json")["best"], 0)
            self.assertEqual(generate.load(d / "metrics-1.json")["counts"]["claims"], 2)
            self.assertEqual(server.call_count, 10)
