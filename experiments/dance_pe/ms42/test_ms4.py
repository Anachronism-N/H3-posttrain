import unittest,json,random,os
from pathlib import Path
from experiments.dance_pe.ms42.timeline import sweep,dense
from experiments.dance_pe.ms42.spatial import crossings
from experiments.dance_pe.ms42.refinement import related
import numpy as np
EXAMPLES=Path(os.environ.get('MS42_EXAMPLES', Path(__file__).resolve().parent/'examples'))
class TestDense(unittest.TestCase):
    def test_bridge_not_clique(self):
        self.assertEqual(sweep([('a',0,5),('b',3,7),('c',5,8)]),[[0,3,['a']],[3,5,['a','b']],[5,7,['b','c']],[7,8,['c']]])
    def test_endpoint(self):
        self.assertEqual(sweep([('a',2,6),('b',6,7)]),[[2,6,['a']],[6,7,['b']]])
    def test_no_caps(self):
        self.assertEqual(len(sweep([(str(i),0,3)for i in range(200)])[0][2]),200)
    def test_shared_support(self):
        from experiments.dance_pe.ms42.transitions import phases
        for v,peak in [([.20,.13],25),([.13,.20],26)]:
            def f(i,kind,a,b,x):
                return dict(first=a,last=b,event_id=i,kind=kind,values=x,track='arm_B',status='observed_2d')
            events=[f('x0','cross_eyes_up',22,26,[-.4,-.2,.03]+v),f('x1','cross_eyes_down',25,29,v+[-.1,-.4,-.8])]
            m=phases(events)
            self.assertEqual((m['x0']['last'],m['x1']['first'],m['x1']['link']),(peak,peak,'reverse'))
            self.assertEqual(events[0]['last'],26)
    @unittest.skipUnless(EXAMPLES.is_dir(), "Optional local MS4.2 examples")
    def test_extra_sequence(self):
        clip=json.loads((EXAMPLES/'KJZXMiVsLzwUbgEL.json').read_text())
        m=clip['extra_meta']
        self.assertEqual(m['x0004']['last'],25)
        self.assertEqual(m['x0005']['previous'],'x0004')
        self.assertEqual(m['x0018']['previous'],'x0017')
        for a,b,ids in clip['active_intervals']:
            self.assertFalse({'x0004','x0005'}<=set(ids))
            self.assertFalse({'x0017','x0018'}<=set(ids))
    def test_same_excursion(self):
        from experiments.dance_pe.ms42.transitions import mark_shared_excursions,phases
        def side(i,a,b,delta):
            return dict(event_id=i,kind='lateral_out',track='leg_A',first=a,last=b,
                        status='observed_2d',flags=[],delta=delta)
        x=[side('x0',42,46,.46),side('x1',42,50,.60),side('x2',53,56,.41)]
        mark_shared_excursions(x)
        self.assertEqual(set(phases(x)),{'x1','x2'})
        self.assertEqual(x[0]['same_phase_as'],'x1')
        self.assertEqual(x[0]['delta'],.46)
    def test_random(self):
        rr=random.Random(11)
        for _ in range(60):
            ints=[(str(i),*sorted(rr.sample(range(81),2)))for i in range(50)]
            runs=sweep(ints)
            for f in range(80):
                want={k for k,a,b in ints if a<=f<b}
                self.assertEqual({k for a,b,ids in runs if a<=f<b for k in ids},want)
    def test_dropout(self):
        x=np.array([-1,-1,0,1,1]);valid=np.array([1,1,0,1,1],bool)
        self.assertEqual(list(crossings(x,valid,-.4,.4)),[])
        self.assertEqual(list(crossings(x,~np.zeros(5,bool),-.4,.4)),[(0,4,1)])
    @unittest.skipUnless(EXAMPLES.is_dir(), "Optional local MS4.2 examples")
    def test_motion(self):
        clip=json.loads((EXAMPLES/'KJZXMiVsLzwUbgEL.json').read_text())
        self.assertEqual(len(clip['events']),76)
        self.assertEqual(related(clip),clip['relations'])
        ev={e['kind']:e for e in clip['extra']if not e['flags']}
        out=ev['lateral_out'];ret=ev['lateral_return']
        self.assertEqual((out['first'],out['last'],ret['first'],ret['last']),(22,25,25,29))
        active=next(ids for a,b,ids in clip['active_intervals']if a<=22<b)
        self.assertIn(out['event_id'],active)
        self.assertTrue({'arm_A','arm_B'}<={clip['source_meta'][u]['track'] for u in active if u.startswith('e')})
    def test_reverse(self):
        p=np.zeros((81,24,4));p[:,:,2:]=1
        for j in range(2,14):
            p[:,j,0]=280 if j in (2,3,4,8,9,10)else 420
            p[:,j,1]=380 if j<8 else 660
        def f(i,a,b,d):
            return dict(event_id=f'e{i:04d}',kind='horizontal',direction=d,text='一侧手腕',support=dict(signal='right_wrist_relative_shoulder_horizontal',frame_indices=list(range(a,b+1)),joint_indices=[2,4,5,8,11]))
        ev=[f(0,1,5,1),f(1,5,9,-1),f(2,10,13,-1),f(3,33,38,1)]
        def labels():
            r=dense(dict(events=ev),p,[])
            return [m.get('link') for m in r['source_meta'].values()]
        self.assertEqual(labels(),[None,'reverse','near_same','after_gap'])
        p[6,4,3]=0
        self.assertEqual(labels(),[None,'uncertain','uncertain','after_gap'])
    @unittest.skipUnless(EXAMPLES.is_dir(), "Optional local MS4.2 examples")
    def test_risk(self):
        clip=json.loads((EXAMPLES/'wVumJqbkiQzfbwst.json').read_text())
        self.assertEqual(len(clip['events']),47)
        for e in clip['extra']:self.assertEqual(e['event_id']in clip['ms_text'],not bool(e['flags']))
if __name__=='__main__':unittest.main()
