from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from dance_pe import fidelity as f


class FidelityTests(unittest.TestCase):
    def setUp(self):
        self.xy = np.zeros((81,134,2))
        self.xy[:,2,0] = self.xy[:,8,0] = 200
        self.xy[:,5,0] = self.xy[:,11,0] = 320
        self.xy[:,8,1] = 225
        self.xy[1,4,1] = 70

    def test_no_new_spatial_relation(self):
        s = 'Press both hands together at the chin.'
        for bad in ('Bring both hands behind the back.', 'Cross the wrists at the chin.'):
            self.assertFalse(f.clean_guard(s,bad))
        self.assertTrue(f.clean_guard(s,'Bring both hands close at the chin.'))
        self.assertTrue(f.clean_guard('Hold both hands behind your back.',
                                      'Keep both hands behind the back.'))

    def test_reject_side_swap(self):
        a = 'Extend the screen-left arm and lower the screen-right hand.'
        b = 'Extend the screen-right arm and lower the screen-left hand.'
        self.assertFalse(f.clean_guard(a,b))

    def test_only_unique_local_changes(self):
        fix = dict(old='raising',new='lowering',evidence='The wrist descends.')
        self.assertEqual(f.apply_patch('Bend, raising the fist.',fix),'Bend, lowering the fist.')
        with self.assertRaises(ValueError):
            f.apply_patch('Bend, raising one arm and raising the other.',fix)
        self.assertFalse(f.in_scope(['Is the torso really back-facing?'],fix))

    def test_trajectory(self):
        msg = f.triggers('Raise the screen-left fist.',self.xy,0,1,'')
        self.assertIn('DOWN',msg[0])
        self.xy[0,2] = np.nan
        self.assertFalse(f.trace(self.xy,0,1))
        self.assertFalse(f.triggers('Raise the screen-left fist.',self.xy,0,1,''))

    def test_facing(self):
        t = 'Hold the turned-back position.'
        self.assertTrue(f.back_uncertain(t,self.xy,0,1))
        self.xy[:2,[2,5,8,11],0] = [320,200,320,200]
        self.assertFalse(f.back_uncertain(t,self.xy,0,1))
        self.assertFalse(f.back_uncertain('Bring the arm back down.',self.xy,4,6))

    def test_failed_cleanup_keeps_source(self):
        with patch.object(f,'ask',return_value=['Move the hands behind the back.']):
            self.assertEqual(f.tidy(Path('.'),[('Clasp hands at chin.','contact')],'test'),
                             ['Clasp hands at chin.'])

    def test_no_automatic_whole_sentence_recovery(self):
        src = 'Raise the screen-left hand and lower the screen-right arm.'
        pre = dict(f=[0,1],text=src)
        old = dict(f=[0,1],text='Raise the opposite arm.',reason='residual uncertainty')
        with patch.object(f,'ask',return_value=[src]):
            data=f.prepare(Path('.'),[old],[src],[pre],[pre])
        self.assertEqual(data[0]['text'],src)
        self.assertNotEqual(old['text'],src)
        self.assertEqual(old['f'],data[0]['f'])

    def test_wrong_intervals_raise(self):
        with self.assertRaises(ValueError):
            f.prepare(Path('.'),[dict(f=[0,1])],['Stand.'],[dict(f=[0,2])],[dict(f=[0,1])])

    def test_disputed_profile_is_not_inverted(self):
        self.xy[:,2,0]=300
        self.xy[:,0,0]=350
        t='Rotate to face screen-left in profile. Lift one arm.'
        self.assertEqual(f.uncertain_profile(t,self.xy,0,1),'Rotate to face sideways. Lift one arm.')
        self.xy[1,0,0]=np.nan
        self.assertEqual(f.uncertain_profile(t,self.xy,0,1),t)

    def test_scope(self):
        self.assertFalse(f.in_scope(['Verify start vs end facing'],dict(old='bring the legs together')))
        self.assertTrue(f.in_scope(['Verify start vs end facing'],dict(old='screen-right profile')))

    def test_preserve_location(self):
        self.assertEqual(f.local_wording('Stand in profile on balls of feet. Keep hands at chin.'),
                         'Stand in profile with heels lifted. Keep hands at chin.')
