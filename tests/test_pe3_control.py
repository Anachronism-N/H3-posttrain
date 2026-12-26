import unittest
import tempfile
from pathlib import Path
import numpy as np

from video_rsi.action_pilot import response, prompts, COMMANDS
from video_rsi.contrast import crop
from video_rsi.time_control import predicates, measure


class TestControls(unittest.TestCase):
    def setUp(self):
        self.xy=np.zeros((81,134,2))
        self.xy[:,2,0]=self.xy[:,8,0]=200
        self.xy[:,5,0]=self.xy[:,11,0]=320
        self.xy[:,8,1]=self.xy[:,11,1]=240
        self.valid=np.ones((81,134),bool)
        self.score=np.ones_like(self.valid,float)

    def test_side(self):
        self.xy[:,4,1]=-100
        self.xy[:,7,1]=100
        self.assertGreater(response(self.xy,self.valid,self.score,'side'),.25)
        self.xy[:,:,0]*=-1
        self.assertLess(response(self.xy,self.valid,self.score,'side'),-.25)

    def test_height(self):
        for y in [-120,200]:
            self.xy[:,[4,7],1]=y
            self.assertLess(response(self.xy,self.valid,self.score,'direction')*y,0)
        self.valid[:,4]=False
        self.assertIsNone(response(self.xy,self.valid,self.score,'direction'))

    def test_timed(self):
        self.xy[3,[4,7],1]=-100
        self.assertGreater(measure(self.xy,self.valid,self.score,0,3,'direction'),.12)
        self.assertLess(measure(self.xy,self.valid,self.score,3,6,'direction'),-.12)
        self.valid[0,4]=False
        self.assertIsNone(measure(self.xy,self.valid,self.score,0,3,'direction'))

    def test_grammar(self):
        self.assertEqual(predicates('Lower both hands.'),[('direction',-1)])
        self.assertEqual(predicates('Raise the screen-right hand above the head.'),[('side',-1)])
        self.assertFalse(predicates('Lower both arms, then turn.'))

    def test_context(self):
        row={'events':[dict(f=[0,10],text='Start.'),dict(f=[24,56],text='Middle.'),
                       dict(f=[73,80],text='Finish.')]}
        for kind,(old,new) in COMMANDS.items():
            for mode in ('short','dense'):
                a,b=prompts(row,kind,mode)
                self.assertEqual(a.replace(old,new),b)
                self.assertNotIn('Middle.',a)

    def test_frames(self):
        from PIL import Image
        import io
        out=io.BytesIO()
        Image.new('RGB',(672,1200)).save(out,format='JPEG')
        self.assertEqual(len(crop([out.getvalue()]*9,7,11)),5)
