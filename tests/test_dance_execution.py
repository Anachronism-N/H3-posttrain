"""Network-free checks for parallel execution, caching and opt-in decoding modes."""
import io
import json
import os
from pathlib import Path
import tempfile
from threading import Barrier, Lock
from concurrent.futures import ThreadPoolExecutor
import time
import unittest
from unittest.mock import patch

from dance_pe import execution as ex, model


def response(reply):
    return io.BytesIO(json.dumps(dict(choices=[dict(message=dict(content=reply),
                                                   finish_reason="stop")])).encode())


class ExecutionTests(unittest.TestCase):
    def test_order_concurrency_and_isolation(self):
        first_pair = Barrier(2, timeout=5)
        lock = Lock()
        active = peak = total = 0

        def fake(request, timeout):
            nonlocal active, peak, total
            self.assertEqual(request.full_url, "http://stub.invalid/v1/chat/completions")
            with lock:
                active += 1
                peak = max(peak, active)
                total += 1
                i = total
            if i <= 2:
                first_pair.wait()
            time.sleep(.003)
            with lock:
                active -= 1
            return response('{"ok":1}')

        def clip(tag):
            ex.RECEIPTS.set([])
            ex.TIMINGS.set([])

            def one(index):
                if index == 0:
                    time.sleep(.01)
                model.ask(Path(tmp) / tag, tag+str(index), str(index))
                return index

            values = ex.ordered(one, range(4))
            one(4)  # This call runs on a clip thread sharing the HTTP gate.
            self.assertEqual(values, list(range(4)))
            self.assertEqual([r["stage"] for r in ex.TIMINGS.get()], [tag+str(i) for i in range(5)])
            self.assertEqual([r["path"] for r in ex.TIMINGS.get()], ex.RECEIPTS.get())
            self.assertTrue(all(not r["cached"] for r in ex.TIMINGS.get()))

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"PE_OFFLINE":"0"}), \
                patch.object(model, "ENDPOINT", "http://stub.invalid/v1"), \
                patch.object(model.urllib.request, "urlopen", side_effect=fake), \
                ex.jobs(2, ex.Policy()) as execute, ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda tag: execute(clip, tag), ["a","b","c"]))
        self.assertEqual((total,peak), (15,2))

    def test_cache_keys_and_resampling(self):
        seen = []
        def fake(request,timeout):
            seen.append(json.loads(request.data)["chat_template_kwargs"]["enable_thinking"])
            return response("bad" if len(seen)==1 else '{"ok":1}')

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"PE_OFFLINE":"0"}), \
                patch.object(model, "ENDPOINT","http://stub.invalid/v1"), \
                patch.object(model.urllib.request,"urlopen",side_effect=fake):
            def predict(policy):
                def run():
                    ex.TIMINGS.set([])
                    model.ask(Path(tmp), "local34F6", "probe", think=True)
                    return [t["cached"] for t in ex.TIMINGS.get()]
                with ex.jobs(0,policy) as execute:
                    return execute(run)
            self.assertEqual(predict(ex.Policy()),[False,False])
            self.assertEqual(predict(ex.Policy()),[True,True])
            self.assertEqual(predict(ex.Policy(direct_local=True)),[False])
            self.assertEqual(seen,[True, True, False])

    def test_ablations_independent(self):
        settings = ex.Policy(direct_grammar=True)
        self.assertFalse(settings.thinking("language32",True))
        self.assertTrue(settings.thinking("local34F31",True))
        for p in [settings,ex.Policy(True,True,True)]:
            for key in ["review0", "draft27", "localcheck42"]:
                self.assertTrue(p.thinking(key, True))
            self.assertFalse(p.thinking("facts34F6",False))

    def test_exception_joins_queued_work_and_no_nested_deadlock(self):
        finished = []
        def job(n):
            if n==0:
                raise ValueError("expected")
            finished.extend(ex.ordered(lambda j:j,[n]))
        with ex.jobs(2,ex.Policy()) as run:
            with self.assertRaisesRegex(ValueError,"expected"):
                run(ex.ordered,job,[0,1,2])
            self.assertCountEqual(finished, [1,2])
