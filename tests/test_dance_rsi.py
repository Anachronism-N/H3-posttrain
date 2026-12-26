import unittest
import numpy as np
from dance_pe import rsi_skill as sk, rsi_fit as fit, rsi_report as report
from dance_pe.rsi_trial import options


class CaptionRsi(unittest.TestCase):
    def test_position_counterbalance(self):
        r=dict(original='Hand high',candidate='Hand low')
        self.assertEqual(options(r,True),options(r,False)[::-1])
        for votes in ('AA','BB','AB','BA','UU','TU','BU'):
            xy=np.zeros((3,134,2))
            x=fit.features(dict(**r,f=[0,2]),xy,votes)
            self.assertEqual(fit.decide(dict(x=x),fit.START),votes=='BB')

    def test_harm_counts_and_ties(self):
        table=fit.score([dict(y=y)for y in 'AABUT'],lambda r:True)
        self.assertEqual([table[k]for k in ('correct','decisive','wins','harm','unclear')],[1,3,1,2,2])
        self.assertLess(table['utility'],0)

    def test_split_isolation(self):
        with self.assertRaises(ValueError):
            fit.search([dict(split='dev')],[dict(split='test')],None,False)

    def test_preference_export(self):
        d=[dict(id='x',sha='a',f=[1,3],original='a',candidate='b',topic='side',split=s,y=y)
           for s in ('dev','cal','test')for y in 'ABUT']
        q=list(report.preferences(d))
        self.assertEqual([r['chosen']for r in q],['a','b'])
        self.assertTrue(all(r['review_required'] and not r['train_ready']for r in q))

    def test_gate_and_noise(self):
        original=dict(correct=10,wrong=8,abstain=2,side=3,motion=7)
        self.assertFalse(sk.improves(dict(original,correct=16,wrong=2,side=10,motion=6),original,1))
        self.assertFalse(sk.improves(dict(original,correct=11,wrong=7,side=4),original,1))
        self.assertTrue(sk.improves(dict(original,correct=12,wrong=6,side=5),original,1))

    def test_unknown_not_a_correct_answer(self):
        rows=[dict(task='motion',target='up',votes=[dict(answer=k)for k in ('up','unknown','down')])]
        self.assertEqual(sk.noise(rows),1)
        self.assertEqual(sk.measure(rows,1)['correct'],0)
        self.assertEqual(sk.measure(rows,1)['wrong'],0)
        self.assertEqual(sk.measure(rows,2)['wrong'],1)

    def test_rouge_does_not_verify_direction(self):
        t='Hold the screen-left hand beside the face.'
        self.assertEqual(fit.rouge_l(t,t),1)
        self.assertGreater(fit.rouge_l(t,t.replace('left','right')),.8)
