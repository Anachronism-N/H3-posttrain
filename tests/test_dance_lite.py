"""Local tests with synthetic observations. The test suite never needs an API key."""
import unittest
import json
import tempfile
from unittest.mock import patch
from pathlib import Path
import numpy as np
from dance_pe import lite, execution, vision


class LiteTests(unittest.TestCase):
    def test_budget_and_clock(self):
        p={'xy':np.zeros((81,134,2)), 'valid':np.zeros((81,134),dtype=bool),
           'score':np.zeros((81,134))}
        row=dict(id='dummy',split='test',fps=16,frame_count=81,events=[],extra=[],
                 video_sha256='test',pose_sha256='test')
        def run(txt,checked):
            calls=[]
            def fake(folder,stage,prompt,images=(),validate=lambda v:v,think=False):
                calls.append((stage,think,len(images)))
                if stage=='liteEdit':
                    return validate({'lines':[[i,'Raise both feet.'] for i in range(3)]})
                if stage.startswith('liteCheck'):
                    i=int(stage[9:])//27
                    return validate({'checks':[dict(id=i,evidence='held.',decision='unclear')]})
                a=int(''.join(c for c in stage if c.isdigit()))
                return validate(dict(events=[dict(f=[a,a+26],text=txt)]))
            with tempfile.TemporaryDirectory() as d, patch.object(lite.model,'ask',side_effect=fake), \
                patch.object(vision,'view',side_effect=lambda f,a,b,**kw:list(range(max(a,0),min(80,b)+1))):
                folder=Path(d)
                notes=lite.observe([],folder)
                out=lite.generate(row,p,folder,[],notes)
                self.assertEqual(out['caption'],' '.join([txt]*3))
                self.assertEqual([e['f'] for e in out['events']],[[0,26],[27,53],[54,80]])
                self.assertEqual(len(calls),10 if checked else 7)
                self.assertEqual(sum(x[1]for x in calls),3)
                self.assertTrue(all((x[0].startswith('liteFuse'))==x[1] for x in calls))
                self.assertLessEqual(max(n for _,_,n in calls),32)
                self.assertEqual([e['blind'] for e in out['events']],[[0],[1],[2]])
        run('Hold the arms low.',False)
        run('Turn toward screen-left.',True)

    def test_patches(self):
        e=dict(text='Raise the screen-left arm and hold the other arm still.')
        def fix(old,new):
            return lite.apply(e,dict(decision='fix',old=old,new=new))
        for source,dst in [('arm','leg'),('Hold','Release'),('Raise','Raise then clap twice and then touch the chest'),('Raise','Camera')]:
            self.assertEqual(fix(source,dst),e['text'])
        self.assertTrue(fix('Raise','Lower').startswith('Lower'))

    def test_closeup(self):
        xy=np.full((81,134,2),np.nan)
        xy[24,4,:]=[330,330]
        hints=[dict(f=[22,26],region='hands')]
        self.assertEqual(lite.closeup(xy,hints,0,26)['frame'],24)
        self.assertIsNone(lite.closeup(xy,hints,27,53))

    def test_reject_gap(self):
        with patch.object(vision,'view',return_value=[]),patch.object(lite.model,'ask',
                side_effect=lambda folder,stage,q,images,verify,think:verify({'events':[{'f':[0,25],'text':'Stand.'}]})):
            with self.assertRaises(ValueError):lite.fuse([],None,[],[],np.zeros((81,134,2)),[])

    def test_transition_flag(self):
        with tempfile.TemporaryDirectory() as d,patch.object(vision,'view',return_value=[]),\
              patch.object(lite.model,'ask',return_value=[dict(id=0,decision='transition',evidence='A cut.')]):
            ans=lite.audit([],Path(d),[dict(f=[0,2],text='Scene transition.')],np.zeros((81,134,2)))
            self.assertFalse(ans[0]['include_in_caption'])

class SideReviewTests(unittest.TestCase):
    def test_preserve_original_and_refuse_mismatch(self):
        from dance_pe.lite_side_review import candidate
        row=dict(pe='lite-1',caption='Raise the screen-left arm.',qc={},
                 events=[dict(f=[3,7],include_in_caption=True,text='Raise the screen-left arm.',flags=[])])
        audit=[dict(accepted=True,f=[3,7],text='Raise the screen-right arm.',checked=row['caption'])]
        new=candidate(row,audit,[row['caption']])
        self.assertIn('screen-right',new['caption'])
        self.assertIn('screen-left',row['caption'])
        self.assertFalse(row['events'][0]['flags'])
        self.assertEqual(new['qc']['side_held_back'],1)
        audit[0]['f']=[4,7]
        with self.assertRaises(ValueError):candidate(row,audit,[row['caption']])
