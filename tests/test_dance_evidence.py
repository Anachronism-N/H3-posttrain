from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from dance_pe import evidence_guard as g


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.x=np.full((81,134,2),np.nan)
        self.obs=dict(scene='single',feet='visible',hands='mixed',fingers='unclear',facing='front',
                      left='held_high',right='held_high',finish='apart')

    def edit(self,t,source=None,p=None,d=None,c=None):
        return g.revise(t,source or t,t,self.x[:3],dict(arms={}),self.obs,p or {},d or {},c or {})

    def test_roles_unicode_and_measurement(self):
        self.assertEqual(g.subject('screen‑right leg'),g.subject('screen-right leg'))
        self.assertIsNone(g.leg_inward(self.x))
        self.x[:2,10,0]=[335,329]
        self.x[:2,13,0]=[520,350]
        self.assertEqual(g.leg_inward(self.x[:2]),'right')
        self.x[:2,10,0]=[335,408]
        self.assertIsNone(g.leg_inward(self.x[:2]))

    def test_approach_must_corrob_or_retain(self):
        t='Lift the screen-right arm up to join the raised screen-left arm.'
        self.assertEqual(self.edit(t)[0],t)
        self.assertIn('toward',self.edit(t,p={'end':'apart'})[0])
        self.obs['finish']='overlap'
        self.assertEqual(self.edit(t,p={'end':'apart'})[0],t)

    def test_keep_concurrent_and_no_generated_text(self):
        self.obs['change']='Invent a backflip.'
        t='Raise the screen-right arm up to head height while bending both knees.'
        v=self.edit(t,p={'path_right':'starts_high_drops'},d={'arms':'one_lowers','elbow':'rises'})[0]
        self.assertIn('as the elbow rises while bending both knees',v)
        self.assertNotIn('backflip',v)

    def test_no_motion_for_hold(self):
        t='Raise both hands to shoulder height.'
        self.assertEqual(self.edit(t,p={'state':'stay_raised'})[0],'Keep both hands at shoulder height.')
        self.obs['right']='rises'
        self.assertEqual(self.edit(t,p={'state':'stay_raised'})[0],t)

    def test_transition_not_exported_keeps_source(self):
        self.obs['scene']='dissolve'
        a=dict(f=[1,2],text='Cross both hands.')
        b=dict(f=[3,5],text='Stand still.')
        with tempfile.TemporaryDirectory() as tmp,patch.object(g,'observe',return_value=self.obs),patch.object(g,'probe',return_value={}):
            out=g.check(Path(tmp),[],[a,b],self.x,[a,b],[a['text'],b['text']])
            self.assertEqual(out[0]['text'],a['text'])
            self.assertFalse(out[0]['include_in_caption'])
            self.assertEqual(g.text_for_caption(out),b['text'])
            self.assertEqual(len(json.loads((Path(tmp)/'evidence34.json').read_text())),2)
            self.assertNotIn('include_in_caption',a)

    def test_reject_mismatched_intervals(self):
        with self.assertRaises(ValueError):
            g.check(None,[],[dict(f=[0,1])],self.x,[dict(f=[0,2])],['x'])

    def test_side_lean_with_missing_joints(self):
        self.x[:3,[2,5,8,11]]=[[50,60],[120,60],[150,240],[220,240]]
        self.assertEqual(g.side_lean(self.x),'left')
        self.assertIsNone(g.side_lean(self.x[:1]))
        self.assertFalse(g.releasing_knees(self.x))

    def test_height_and_direction_not_conflated(self):
        t='Draw both hands down from overhead to chest height.'
        self.assertEqual(g.end_check(t,self.x,{'height':'chest'},[],[]),t)
        self.assertIn('toward chest height',g.end_check(t,self.x,{'height':'above'},[],[]))
        self.assertEqual(g.spatial_edit(t,{},self.obs,[],[]),t)

    def test_vertical_not_inferred_from_blur(self):
        t='Keep one leg raised vertically with a pointed foot.'
        self.assertEqual(g.spatial_edit(t,dict(line='diagonal',digits='blurred'),{},[],[]),
                         'Keep one leg raised diagonally.')
