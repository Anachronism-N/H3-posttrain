import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from dance_pe import grounding as g


class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((3,134,2))
        self.x[:,2:5,0]=200
        self.x[:,5:8,0]=320
        self.x[:,8]=[200,200]
        self.x[:,11]=[320,200]
        self.x[:,4,1]=[160,112,60]

    def test_mirror_involution_and_convention(self):
        v=dict(chest_end='right',nose_end='left',left_wrist='up',right_wrist='down',left_path='right')
        mirror=g.unmirror(v)
        self.assertEqual(mirror['right_path'],'left')
        self.assertEqual(mirror['right_wrist'],'up')
        self.assertEqual(g.unmirror(mirror),v)
        self.assertEqual(g.stable_y(self.x,'left'),'up')
        self.x[:,:,0]=704-self.x[:,:,0]
        self.assertEqual(g.stable_y(self.x,'right'),'up')

    def test_invalid_or_reversing_tracks(self):
        for mid in (np.nan,250,0):
            self.x[1,4,1]=mid
            self.assertIsNone(g.stable_y(self.x,'left'))
        self.x[1,4,1]=110
        self.x[1,5,0]=148
        self.assertIsNone(g.stable_y(self.x,'left'))

    def test_crossed_wrist_does_not_rename_arm(self):
        self.x[:,4,0]=350
        self.assertEqual(g.stable_y(self.x,'left'),'up')
        self.assertIsNone(g.stable_y(self.x,'right'))

    def test_turning_head_is_not_turning_torso(self):
        t='Turn to left profile facing screen-left.'
        def audit(a,b):
            return g.constrain(t,t,self.x,['torso vs head'],dict(chest_end=a,nose_end='right'),
                               dict(chest_end=b,nose_end='right'))
        self.assertEqual(audit('left','left'),t)
        self.assertEqual(audit('left','right'),'Turn into profile.')

    def test_digit_fallback_preserves_other_limbs(self):
        t='Raise the screen-right index finger and bend the knee.'
        r='Hold the screen-right thumbs-up.'
        self.assertEqual(g.constrain(t,r,self.x,['digit substitution'],{},{}),t)
        t='Raise the screen-right index finger.'
        self.assertEqual(g.constrain(t,r,self.x,['digit substitution'],{},{}),r)

    def test_swap_requires_complete_chain(self):
        self.x[:,7,0]=[320,260,210]
        t='Sweep the screen-left arm across the chest to point screen-right.'
        self.assertTrue(g.opposite_sweep(t,self.x))
        self.x[1,6]=np.nan
        self.assertFalse(g.opposite_sweep(t,self.x))

    def test_no_term_reversal_with_explicit_conflict(self):
        t='Drop the screen-left arm.'
        self.assertEqual(g.constrain(t,t,self.x,['vertical path'],dict(left_wrist='up'),
                                     dict(left_wrist='down')),t)

    def test_no_new_timing_or_silent_acceptance(self):
        e=dict(text='Lower the screen-left hand to the waist, fingers open.',f=[0,2],motion=['e1'])
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(g,'vote',side_effect=g.model.InspectionError('unavailable')):
                result=g.check(Path(tmp),[],self.x,[e],[e],[e['text']])[0]
            self.assertEqual(result['text'],e['text'])
            self.assertTrue(result['needs_review'])
            self.assertNotIn('needs_review',e)
            self.assertEqual(result['motion'],['e1'])
            with self.assertRaises(ValueError):
                g.check(Path(tmp),[],self.x,[e],[dict(e,f=[1,2])],[e['text']])
