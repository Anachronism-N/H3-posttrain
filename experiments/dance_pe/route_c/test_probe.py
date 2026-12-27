import unittest
import numpy as np
if __package__:
    from .probe import support, propose
else:
    from probe import support, propose


class TestProbe(unittest.TestCase):
    def setUp(self):
        x = np.zeros((81,134,2))
        x[:,[2,5]] = [[150,150],[250,150]]
        x[:,[8,11]] = [[155,250],[245,250]]
        x[:,[14,15]] = [[195,120],[205,120]]
        x[:,[10,13]] = [[180,350],[220,350]]
        x[:,[4,7]] = [[100,170],[300,170]]
        self.x = x
        self.m = np.ones((81,134),dtype=bool)
        self.m[9:] = False

    def spread(self):
        self.x[:9,13,0] = [220,220,220,235,250,265,285,285,285]

    def test_open_close(self):
        self.spread()
        self.assertEqual(propose(self.x,self.m)[0]['candidate'],'ankle_gap_increases')
        self.x[:9] = self.x[8::-1].copy()
        self.assertEqual(propose(self.x,self.m)[0]['candidate'],'ankle_gap_decreases')

    def test_no_bridge(self):
        self.spread()
        self.m[4,10] = False
        self.assertFalse(support(self.m)['ankles'])
        self.assertEqual(propose(self.x,self.m),[])

    def test_crossing(self):
        self.spread()
        self.x[4,:][[10,13]] = self.x[4,[13,10]]
        self.assertEqual(propose(self.x,self.m),[])

    def test_still_or_pan(self):
        self.x[:,:,0] += np.arange(81)[:,None]*6
        self.assertEqual(propose(self.x,self.m),[])

    def test_rise(self):
        self.x[:9,4,1] = [170,170,170,150,130,110,100,100,100]
        self.m[:,7] = False
        self.assertEqual(propose(self.x,self.m)[0]['candidate'],'wrist_below_shoulders_to_above_eyes')
        self.assertTrue(support(self.m)['either_wrist_eyes'])
        self.assertFalse(support(self.m)['both_wrists_eyes'])
        self.m[5,4]=False
        self.assertEqual(propose(self.x,self.m),[])

    def test_different_wrists(self):
        self.m[0:5,4]=False
        self.m[5:9,7]=False
        self.assertFalse(support(self.m)['either_wrist_eyes'])

    def test_scale_change(self):
        self.spread()
        self.x[4, [8,11],1] += 40
        self.assertEqual(propose(self.x,self.m),[])


if __name__=='__main__':
    unittest.main()
