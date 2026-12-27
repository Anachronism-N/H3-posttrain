"""Read-only reporting over synthetic batch outputs, without model calls."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from dance_pe import speed_report as report


class SpeedReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.batch = self.root / 'speed-0000-of-0001.json'
        self.meta = dict(done=2, failed=0, reused=0, workers=2, request_workers=0,
                         elapsed_s=10, ids=['a', 'b'], endpoint='secret')
        self.batch.write_text(json.dumps(self.meta))
        for uid, stages, seconds in [('a', ['draft0', 'facts34F2', 'local34F2'], 8),
                                     ('b', ['review32', 'language32'], 6)]:
            folder = self.root / 'data' / uid
            folder.mkdir(parents=True)
            calls = [dict(path=s + '-abcdef.json', stage=s, cached=False, elapsed_s=1)
                     for s in stages]
            usage = dict(prompt_tokens=50, completion_tokens=10, prompt='secret',
                         prompt_tokens_details=dict(image_tokens=30),
                         completion_tokens_details=dict(reasoning_tokens=9))
            rows = [dict(path=c['path'], usage=usage, status='stop') for c in calls]
            (folder / 'receipts.json').write_text(json.dumps(rows))
            (folder / 'timing.json').write_text(json.dumps(dict(calls=calls, elapsed_s=seconds)))

    def test_clean(self):
        result = report.summarize(self.root)
        self.assertEqual(result['timing']['clips_per_hour'], 720)
        self.assertEqual(result['timing']['clip_p50_s'], 7)
        self.assertEqual(result['overall']['requests'], dict(mean=2.5, p50=2.5, total=5))
        self.assertEqual(set(result['stages']), {'draft','review','facts34','local34','language32'})
        self.assertEqual(result['stages']['draft']['requests']['p50'], .5)
        self.assertEqual(result['stages']['review']['image']['mean'], 15)
        self.assertEqual(result['overall']['prompt']['p50'], 125)
        self.assertEqual(result['overall']['reasoning']['total'], 45)
        self.assertEqual(result['overall']['completion']['total'], 50)

    def test_shards_resume_failures_and_missing_files(self):
        for invalid in (dict(failed=1), dict(ids=['a', 'a']), dict(reused=1),
                        dict(elapsed_s=0), dict(done=1)):
            self.batch.write_text(json.dumps({**self.meta, **invalid}))
            self.assertIsNone(report.summarize(self.root)['timing'])
        self.batch.write_text(json.dumps(self.meta))
        self.batch.rename(self.root / 'speed-0000-of-0002.json')
        result = report.summarize(self.root)
        self.assertIsNone(result['timing'])
        self.assertEqual(result['overall']['requests']['total'], 5)

    def test_cache_missing_and_mismatched_timings(self):
        path = self.root / 'data/a/timing.json'
        base = path.read_text()
        for change in (dict(cached=True), dict(path='unrelated'), dict(elapsed_s=-1)):
            timing = json.loads(base)
            timing['calls'][0].update(change)
            path.write_text(json.dumps(timing))
            self.assertIsNone(report.summarize(self.root)['timing'])
        path.unlink()
        self.assertIsNone(report.summarize(self.root)['timing'])

    def test_legacy_retry_and_no_sensitive_fields(self):
        self.batch.unlink()
        path = self.root / 'data/a/receipts.json'
        rows = json.loads(path.read_text())
        rows += [rows[0], dict(path='secret-hash.json'), dict(path='probe-hash.blocked')]
        path.write_text(json.dumps(rows))
        out = io.StringIO()
        with patch('sys.argv', ['speed_report', str(self.root), '--json']), redirect_stdout(out):
            report.main()
        self.assertNotIn('secret', out.getvalue())
        result = json.loads(out.getvalue())
        self.assertEqual(result['overall']['requests']['total'], 8)
        self.assertEqual(result['overall']['completion']['total'], 50)
        for name in ('duplicate_paths', 'blocked', 'missing_usage'):
            self.assertEqual(result['counts'][name], 1)
        self.assertIsNone(result['timing'])
