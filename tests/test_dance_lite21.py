import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dance_pe import contact21, evidence21, lite21, lite2, model, speed_report


class TestLite21(unittest.TestCase):
    def setUp(self):
        self.text='Lift the screen-left arm at chest height and keep the other arm down.'
        self.rows={0:(5,self.text)}
        self.patch=dict(first=0,last=5,kind='side',old='screen-left arm',new='screen-right arm',why='F2 shows the lifted elbow on the right.')

    def test_unique_and_atomic(self):
        for old,new in [('arm','leg'),('screen','body'),('arm at chest','clap'),('screen-left','left'),('shoulder','screen-right')]:
            self.assertTrue(lite21.reject(self.text,old,new))
        self.assertTrue(evidence21.protective(self.text,dict(old='left',new='screen-right')))

    def test_candidates(self):
        z=lite21.proposals(self.rows,[None,{},dict(self.patch,first=True),dict(self.patch,new=1),self.patch])
        self.assertEqual(len(z),1)
        items=lite21.ballots(self.rows,z)
        self.assertEqual(items,lite21.ballots(self.rows,z))
        self.assertEqual(set(items[0]),{'id','f','A','B'})
        self.assertIn('[[screen-right arm]]',items[0][z[0]['target']])

    def test_abstain(self):
        for mode in ('duplicate','wrong','missing','unknown','empty'):
            z=lite21.proposals(self.rows,[self.patch])
            lite21.ballots(self.rows,z)
            label=z[0]['target']
            v=dict(id=0,pick=label,why='F1 shows the raised arm.')
            votes={'duplicate':[v,v],'wrong':[dict(v,pick='B' if label=='A' else 'A')],
                   'missing':[],'unknown':[dict(v,pick='?')],'empty':[dict(v,why='')]}
            self.assertEqual(lite21.resolve(self.rows,z,votes[mode])[0],self.text)

    def test_citation(self):
        for why,keep in [('F1 raised from the right.',True),('F17 raised.',False),('F3 unclear arm.',False)]:
            edit=dict(self.patch,source='paired',accepted=True,decision=why)
            output,patches=evidence21.combine(self.rows,[],[edit])
            self.assertEqual(keep,patches[0]['accepted'])
            self.assertEqual(keep,output[0]!=self.text)

    def test_overlap(self):
        a=dict(self.patch,source='paired',accepted=True,decision='F1 right')
        b=dict(self.patch,source='paired',accepted=True,decision='F2 right')
        text,edits=evidence21.combine(self.rows,[],[a,b])
        self.assertEqual([x['accepted']for x in edits],[True,False])
        self.assertEqual(text[0],self.text.replace('left','right'))

    def test_danger(self):
        for new in ['grasp the object','clasp the wrists','cross both arms','tap the foot','frame 1','屏幕右手','left arm']:
            self.assertTrue(lite21.reject(self.text,'screen-left arm',new))

    def test_positive_evidence(self):
        t='Cross the hands in front of the chest.'
        def facts(f):
            return list(evidence21.local_claims(t,{'fields':['hands'],'facts':f}))
        self.assertFalse(facts('F1 both forearms form a clear X, wrists close.'))
        self.assertFalse(facts(''))
        self.assertTrue(facts('F1 wrists are close but do not form an X.'))
        self.assertEqual(facts('F3 wrists close; neither hand distinctly higher.')[0][1],'Move the hands')
        self.assertEqual(facts('F3 wrists separate, one higher and one lower.')[0][1],'Move the hands at different heights')

    def test_no_new_contact(self):
        rows={1:(3,'Place both hands clasped behind the head with elbows open.')}
        facts=[dict(first=1,fields=['hands'],facts='F1 wrists overlap near the head.')]
        z=lite21.proposals(rows,[dict(self.patch,kind='cross',first=1,old='clasped behind the head',new='crossed at face level')])
        focus=evidence21.focused(rows,facts,z,lite21.reject,lite21.labels)
        texts,edits=evidence21.combine(rows,focus,[])
        self.assertEqual(texts[1],'Place both hands held near the head with elbows open.')
        self.assertFalse(edits[1]['accepted'])

    def test_no_unrelated_focus(self):
        facts=[dict(first=0,fields=['hands'],facts='F1 hands at face.')]
        z=lite21.proposals(self.rows,[dict(self.patch,kind='turn')])
        e=evidence21.focused(self.rows,facts,z,lite21.reject,lite21.labels)
        self.assertFalse(e[0]['accepted'])

    def test_sampling(self):
        events=[{'f':[i,i],'text':'Cross both hands at waist height.'}for i in range(81)]
        groups=contact21.groups(events)
        self.assertTrue(all(len(ids)<=15 and min(ids)>=0 and max(ids)<=80 for _,ids in groups))
        self.assertEqual([r[0]for rows,_ in groups for r in rows],list(range(81)))
        self.assertEqual(contact21.groups([dict(f=[0,4],text='Lower the leg.')]),[])

    def test_stage(self):
        for name in ['v21check','v21vote','v21contact','v21measure']:
            self.assertEqual(speed_report._stage(name+'14-abc.json'),name)

    def test_preserve_clock(self):
        base={'events':[dict(f=[a,b],text='Extend the arm up and lower it.',include_in_caption=True,flags=[]) for a,b in lite2.BANDS]}
        before=copy.deepcopy(base)
        with tempfile.TemporaryDirectory() as d, patch.object(model,'ask',return_value=[]) as ask,patch.object(lite21.vision,'view',return_value=[]):
            out=lite21.refine(base,None,Path(d))
            self.assertEqual(ask.call_count,6)
            self.assertEqual(out['caption'],' '.join(e['text'] for e in base['events']))
            self.assertEqual(base,before)
            self.assertFalse(json.loads((Path(d)/'edits21.json').read_text()))
            base['events'][0]['f'][1]+=1
            with self.assertRaises(ValueError):
                lite21.refine(base,None,Path(d))

if __name__=='__main__':
    unittest.main()


class TestChainGuard(unittest.TestCase):
    def test_step_chain(self):
        import numpy as np
        x=np.zeros((81,134,2))
        x[:,11:14,0]=110
        p=dict(first=2,last=6,accepted=True,old='lift the screen-left foot',new='lift the screen-right foot')
        self.assertTrue(evidence21.check_step_side(p,x))
        x[4,10,1]=50
        self.assertFalse(evidence21.check_step_side(p,x))
        x[4,10,0]=115
        self.assertTrue(evidence21.check_step_side(p,x))
        x[4,10,0]=float('nan')
        self.assertTrue(evidence21.check_step_side(p,x))
        self.assertFalse(evidence21.check_step_side(dict(p,accepted=False),x))

    def test_split(self):
        original='one leg lowers and the head turns screen-left'
        p=dict(source='paired',first=8,old=original,new='one leg lifts and the head turns screen-right',accepted=True)
        self.assertFalse(evidence21.isolate_attributes(p,original,[]))
        self.assertEqual(p['old'],'one leg lowers')
        self.assertEqual(p['new'],'one leg lifts')
        self.assertTrue(p['partial'])

    def test_obscured_and_stationary(self):
        p=dict(source='paired',kind='turn',first=8,old='screen-right profile',new='screen-left profile',accepted=True)
        obs=[dict(first=8,fields=['torso'],facts='The torso is obscured.')]
        self.assertTrue(evidence21.isolate_attributes(p,p['old'],obs))
        self.assertFalse(evidence21.isolate_attributes(p,p['old'],[]))
        p.update(source='measurement',old='rotate the chest',new='stay still')
        self.assertTrue(evidence21.isolate_attributes(p,p['old'],obs))
