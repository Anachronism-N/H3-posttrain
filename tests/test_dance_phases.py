import unittest
from unittest.mock import patch
import numpy as np
from dance_pe import phases, safe_edit, detail_guard as dg


class Phases(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((4,134,2))
        x=self.x
        x[:,2:5]=[180,300]
        x[:,5:8]=[410,300]
        x[:,[8,11]]=x[:,[2,5]]+[0,200]
        x[:,0]=[300,220]

    def test_mirror_and_reversal(self):
        self.x[:,7,1]=[310,350,420,365]
        for side in ['right','left']:
            info=phases.evidence(self.x,[0,3])
            self.assertEqual(info['arms'][side]['vertical'],['down',2,'up'])
            text=f'Bend the knees while lowering the screen-{side} hand across the body.'
            actual=safe_edit.vertical(text,self.x,info)
            self.assertEqual(actual,text[:-1]+' and then lifting it again.')
            self.x[:,:,0]=704-self.x[:,:,0]

    def test_shoulder_swap(self):
        self.x[1,2,0]=500
        self.assertFalse(phases.evidence(self.x,[0,3])['arms'])

    def test_identity_under_wrist_crossing(self):
        self.x[:,4,0]=[180,258,310,389]
        self.x[:,7,0]=[410,312,250,205]
        info=phases.evidence(self.x,[0,3])
        self.assertEqual(info['arms']['left']['horizontal'],['right'])

    def test_motion_in_both_coordinate_frames(self):
        self.x[:,:,1]+=np.arange(4)[:,None]*35
        self.assertIsNone(phases.evidence(self.x,[0,3])['arms']['right']['vertical'])

    def test_no_new_subject_digit_or_negation(self):
        t='Lift the screen-left hand.'
        for new in [t.replace('left','right'),t.replace('hand','index finger'),'Do not '+t.lower()]:
            self.assertEqual(dg.restrict_flow(t,new),t)

    def test_untracked_hand(self):
        row=self.x[0]
        row[[92,113]]=row[[7,4]]
        row[[100,121]]=row[[92,113]]+[5,40]
        self.assertTrue(dg.paired_hands(row))
        row[7]=np.nan
        with patch.object(dg,'neutral',return_value=dict(visible='two',detail_clear=True,fact='Both hands point up.')):
            self.assertEqual(dg.guarded_still(None,None,self.x,0)['fact'],'unavailable')

    def test_preserve_later_repair_and_times(self):
        a=dict(f=[0,3],text='Lift both hands.')
        b=dict(a,text='Lift both index fingers.')
        c=dict(a,text='Lift both hands to the chest.')
        got,log=safe_edit.check([c],self.x,[a],[a['text']],[a],[b],[dict(f=[2,2],region='hands')])
        self.assertEqual(got,[c])
        with self.assertRaises(ValueError):
            safe_edit.check([a],self.x,[a],[a['text']],[a],[dict(b,f=[1,3])],[])

    def test_no_double_return(self):
        self.x[:,4,1]=[305,315,348,384]
        t='Raise the screen-left hand to shoulder height with fingers extended, then lower it.'
        self.assertEqual(safe_edit.vertical(t,self.x,phases.evidence(self.x,[0,3])),t)
