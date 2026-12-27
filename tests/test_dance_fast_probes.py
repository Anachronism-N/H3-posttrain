"""Offline equivalence checks for optional PE 3.4 request pruning."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from dance_pe import evidence_guard as g


class FastProbeTests(unittest.TestCase):
    def setUp(self):
        self.xy = np.full((81, 134, 2), np.nan)
        self.obs = dict(scene='single', feet='visible', hands='mixed', fingers='up',
                        facing='front', left='held_high', right='held_high', finish='apart',
                        start='', change='', end='')

    def compare(self, text, answers, source=None):
        """Run both modes, including the real question builders, validators and edits."""
        e = dict(f=[1, 3], text=text, phase_risks=['fixture'])
        review = dict(f=e['f'], text=source or text)
        calls = []

        def reply(folder, stage, prompt, images, validate, think=False):
            calls.append((stage, prompt, images, think))
            keys = json.loads(prompt[prompt.index('{'):])
            return validate({k: answers.get(k, 'unclear') for k in keys})

        def run(**options):
            calls.clear()
            with tempfile.TemporaryDirectory() as tmp:
                rows = g.check(Path(tmp), [], [e], self.xy, [review], [text], **options)
                audit, = json.loads((Path(tmp) / 'evidence34.json').read_text())
            return rows[0], audit, calls.copy()

        with patch.object(g, 'observe', return_value=self.obs), \
             patch.object(g.vision, 'view', side_effect=lambda frames, *a, **kw: (a, kw)), \
             patch.object(g.model, 'ask', side_effect=reply):
            base, old, original = run()
            result, audit, fast = run(prune=True)
        self.assertNotIn('skipped_probes', old)
        self.assertEqual(base, result)
        skipped = audit.pop('skipped_probes')
        for name in skipped:
            self.assertTrue(old[name])
            old[name] = {}
        self.assertEqual(old, audit)
        self.assertEqual(len(original) - len(fast), len(skipped))
        for request in fast:
            self.assertIn(request, original)
        return result, skipped, audit

    def test_crossing_keeps_hand_check_but_omits_audit_only_motion(self):
        result, skipped, _ = self.compare(
            'Cross the legs and lift the screen-left arm up to join the raised screen-right arm.',
            {'end': 'apart', 'cross': 'cross'})
        self.assertEqual(skipped, ['motion'])
        self.assertIn('toward', result['text'])

    def test_wrist_path_keeps_entire_motion_group_including_unused_keys(self):
        t = 'Raise the screen-left arm up to head height while crossing the legs.'
        answers = dict(path_left='starts_high_drops', arms='one_lowers', elbow='rises')
        result, skipped, audit = self.compare(t, answers)
        self.assertEqual(skipped, [])
        self.assertEqual(set(audit['motion']), {'arms', 'elbow', 'cross', 'feet'})
        self.assertIn('as the elbow rises', result['text'])
        result, skipped, _ = self.compare(t, dict(answers, path_left='starts_high_stays'))
        self.assertEqual(skipped, ['motion'])
        self.assertEqual(result['text'], t)

    def test_shape_and_reach_depend_on_each_other(self):
        t = 'Start with both hands in fists at shoulder height.'
        result, skipped, _ = self.compare(t, dict(shape='mixed', reach='one_reaches'))
        self.assertEqual(skipped, ['motion'])
        self.assertIn('begin reaching', result['text'])
        _, skipped, _ = self.compare(t, dict(shape='both_up'))
        self.assertEqual(skipped, ['motion', 'conflict'])

    def test_finger_detail_and_hidden_feet_can_still_change_output(self):
        t = 'Lift both arms and fingers pointing up.'
        _, skipped, _ = self.compare(t, {})
        self.assertEqual(skipped, ['local'])
        self.obs['fingers'] = 'unclear'
        result, skipped, _ = self.compare(t, {})
        self.assertEqual(skipped, [])
        self.assertEqual(result['text'], 'Lift both arms.')
        self.obs['feet'] = 'hidden'
        result, skipped, _ = self.compare('Hold both feet beneath the body.', {'feet': 'neither'})
        self.assertEqual(skipped, [])
        self.assertIn('feet not visible', result['evidence_review'])

    def test_umbrella_and_bystander_checks_remain_active(self):
        t = 'Raise the screen-left hand so the open umbrella canopy swings up beside the head.'
        result, skipped, _ = self.compare(t, dict(arms='hold'))
        self.assertEqual(skipped, [])
        self.assertIn('Keep', result['text'])
        self.xy[:, [2, 5, 8, 11], 0] = 600
        result, skipped, _ = self.compare('Turn toward the partner.',
                                          dict(person='left_third', others='yes'))
        self.assertEqual(skipped, [])
        self.assertIn('pose tracks different person', result['evidence_review'])

    def test_concurrent_retraction_preserves_both_groups(self):
        self.obs['change'] = 'The dancer leans back.'
        result, skipped, _ = self.compare(
            'Extend the screen-right leg and hold the screen-right arm.',
            dict(arms='one_lowers', shorten='closer'),
            'Draw the knees in as the screen-left arm lowers.')
        self.assertEqual(skipped, [])
        self.assertIn('restore concurrent leg and arm retraction', result['evidence_edits'])

    def test_endpoint_and_spatial_checks_are_unchanged(self):
        _, skipped, audit = self.compare('Deepen the knee bend before a vertical kick.', {})
        self.assertEqual(skipped, [])
        self.assertIn('bend', audit['endpoint'])
        self.assertIn('line', audit['spatial'])

    def test_hold_requires_two_high_arms(self):
        t = 'Raise both hands to shoulder height.'
        source = 'Hold both hands above the shoulders.'
        result, skipped, _ = self.compare(t, dict(state='stay_raised'), source)
        self.assertEqual(skipped, [])
        self.assertEqual(result['text'], 'Keep both hands at shoulder height.')
        self.obs['right'] = 'rises'
        result, skipped, _ = self.compare(t, dict(state='stay_raised'), source)
        self.assertEqual(skipped, ['local'])
        self.assertEqual(result['text'], t)

    def test_profile_can_require_both_back_and_wrist_checks(self):
        t = 'Hold the visible arm high, then rotate the torso so the back turns toward the viewer.'
        source = 'Lower the hand and arch back in profile.'
        answers = dict(back='arch_in_profile', wrist='moves_down')
        self.obs['facing'] = 'edge_left'
        result, skipped, _ = self.compare(t, answers, source)
        self.assertEqual(skipped, ['motion'])
        self.assertIn('profile arch, not back view', result['evidence_edits'])
        self.assertIn('restore visible hand descent', result['evidence_edits'])
        self.obs['facing'] = 'front'
        result, skipped, _ = self.compare(t, answers, source)
        self.assertEqual(skipped, ['local', 'motion', 'conflict'])
        self.assertEqual(result['text'], t)
