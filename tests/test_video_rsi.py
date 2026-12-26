import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np

from video_rsi import rollout, timing, rgb, evaluate, evolve


class TestIntervention(unittest.TestCase):
    def setUp(self):
        self.t = np.r_[0,np.resize([1,4,4,4,4],36).cumsum()]*5/3 + 1540
        self.b = [.2,.71,1.19,1.7,2.2,2.71,3.23,3.73,4.2,4.7]

    def test_grid(self):
        a = rollout.grid(self.t,self.b,'beat')
        b = rollout.grid(self.t,self.b,'half')
        self.assertTrue(np.all(np.diff(a)>0) and np.all(np.diff(b)>0))
        np.testing.assert_array_equal(a[[0,-1]],self.t[[0,-1]])
        np.testing.assert_allclose(a+b,2*self.t)
        self.assertGreater(np.max(abs(a-b)),.1)
        with self.assertRaises(ValueError):
            rollout.grid(self.t,[.2,.2,.3],'native')

    def test_scattered_target(self):
        import torch
        pos = torch.zeros(1,37*6+12,3,dtype=torch.float64)
        ix = torch.arange(7,7+37*6)
        pos[0,ix,0] = torch.from_numpy(self.t).repeat_interleave(6)
        cond = dict(packed=dict(img_position_ids=pos,img_pos=torch.arange(4,7+37*6)),
                    ref_visual_anchor=torch.zeros(3,96),video_latent_shape=[1,24,37,80,44])
        before = pos.clone()
        a,meta = rollout.intervene(cond,self.b,'beat',.28)
        q = a['packed']['img_position_ids']
        self.assertTrue(torch.equal(pos,before))
        self.assertTrue(torch.equal(q[:,:7],pos[:,:7]))
        self.assertTrue(torch.equal(q[:,-5:],pos[:,-5:]))
        self.assertTrue(torch.equal(q[:,:,1:],pos[:,:,1:]))
        self.assertFalse(torch.equal(q,pos))
        self.assertIs(rollout.intervene(cond,self.b,'native',.28)[0],cond)
        self.assertEqual(len(meta['shift_ms']),37)

    def test_freeze_and_lost_tracking(self):
        xy = np.ones((81,134,2))
        xy[:,8:14,1] = 2
        ok = np.ones((81,134))
        self.assertIsNone(timing.tracks(xy,ok,ok))
        xy[:,3,0] = np.sin(np.arange(81)*.4)
        self.assertIsNone(timing.tracks(xy,ok,ok*0))
        self.assertIsNotNone(timing.tracks(xy,ok,ok))

    def test_phase_and_abstention(self):
        t = np.arange(81)/16
        c = np.repeat(np.cos(4*np.pi*(t-.2))[:,None],10,axis=1)
        self.assertGreater(timing.metric(timing.contrasts(c,np.arange(.2,5,.5)),timing.BASE),1.5)
        self.assertLess(timing.metric(timing.contrasts(c,np.arange(.45,5,.5)),timing.BASE),-1.5)
        self.assertIsNone(timing.contrasts(c,[.25,.75]))
        with self.assertRaises(ValueError):
            timing.metric(c,timing.BASE|dict(weights=[float('nan')]*10))

    def test_rgb_disagreement(self):
        a = [('S',3),('S',8),('S',14),('N',-1)]
        b = [('S',4),('S',28),('S',13),('S',30)]
        with patch.object(rgb,'sheets',return_value=[]),patch.object(rgb,'check',side_effect=[(a,False),(b,True)]):
            r = rgb.judge('unused',list('abcd'),'unused')
        self.assertEqual(r['hits'],2)
        self.assertEqual(r['order'],1)
        self.assertTrue(r['severe'])

    def test_group(self):
        g = [dict(id='x',seed=4,mode=k,timing=v) for k,v in zip(['native','beat','half'],[1,2,None])]
        self.assertEqual(evaluate.compare(g)[0]['timing_vs_native'],1)
        self.assertIsNone(evaluate.compare(g)[0]['timing_vs_half'])
        with self.assertRaises(ValueError):
            evaluate.compare(g[:-1])

    def test_search_does_not_read_test(self):
        with tempfile.TemporaryDirectory() as d:
            for k in ['dev','cal']:
                np.save(Path(d)/(k+'.npy'),np.zeros((40,9,10)))
            r = evolve.search(Path(d),'random')
            self.assertEqual(r['policy'],timing.BASE)
            self.assertFalse(any(x['accepted'] for x in r['history']))


if __name__ == '__main__':
    unittest.main()
