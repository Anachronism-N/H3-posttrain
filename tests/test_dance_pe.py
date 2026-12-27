import io
import tempfile
from pathlib import Path
import tarfile
import unittest
from unittest.mock import patch
import numpy as np
from dance_pe import batch,editor,motion,pipeline,probes,vision


class DancePE(unittest.TestCase):
    def test_timing(self):
        valid=[dict(f=[0,4],text='Raise both arms.'),dict(f=[5,8],text='Open both arms.')]
        self.assertEqual(pipeline.sequence({'events':valid},0,8),valid)
        for k in [4,6,9]:
            with self.assertRaises(ValueError):
                pipeline.sequence({'events':[valid[0],dict(f=[k,8],text='Open both arms.')]},0,8)
        with self.assertRaises(ValueError):
            editor.read_lines({'lines':[[1,'Rise.'],[0,'Stop.']]},2)
        with self.assertRaises(ValueError):
            vision.sentence('[10-15 x0001] Move.')

    def test_motion(self):
        e=dict(event_id='e1',kind='vertical',direction=-1,support={'signal':'left_wrist_relative_shoulder_vertical'})
        x=dict(kind='leg_lift',track='leg_A',event_id='x1',first=0,last=5,text='')
        row=dict(fps=16,frame_count=81,source_meta={'e1':dict(first=0,last=6,flags=['weak_joint'])},
                 events=[e],extra=[x])
        data=motion.english(row)
        self.assertIn('right knee',data[0]['text'])
        self.assertIn('left wrist rises',data[1]['text'])
        self.assertEqual(data[1]['flags'],['weak_joint'])
        self.assertEqual(motion.english(dict(row,events=[],extra=[])),[])

    def test_safety(self):
        for t in ['Shift weight.', 'Make the fingers touch.', 'Turn both palms facing up.', 'Clasp the hands.']:
            self.assertTrue(editor.flags(t))
        self.assertFalse(editor.flags('Bring the hand in front of the chest.'))
        with self.assertRaises(ValueError):
            batch.check_uid('../test')

    def test_pose_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with tarfile.open(root/'pose_01.tar','w') as tar:
                m=tarfile.TarInfo('abc/pose.npz')
                m.size=3
                tar.addfile(m,io.BytesIO(b'abc'))
            self.assertEqual(batch.pose_bytes(root,dict(id='abc',pose_archive='pose_01.tar')),b'abc')

    def test_retry_without_bad_input(self):
        xy=np.zeros((81,134,2))
        old=[dict(f=[5,8],text='Raise both hands.')]
        with patch.object(probes,'view',return_value=[]),patch.object(probes,'ask',return_value='Turn away.') as call:
            r=probes.reobserve([],Path('.'),xy,[dict(region='body',f=[4,7])],old,[])
        self.assertNotIn('Raise both hands',call.call_args.args[2])
        self.assertEqual(r[0]['f'],old[0]['f'])
        self.assertEqual(r[0]['reason'],'wrist ambiguity')

    def test_no_cross_clip_motion(self):
        self.assertEqual(list(motion.runs(np.array([True,True]+[False]*77+[True,True]))),[(0,1),(79,80)])
        self.assertFalse(editor.overlaps({'f':[0,4]},{'f':[5,7]}))




class ScopeTests(unittest.TestCase):
    def test_cropped_waist(self):
        from dance_pe.limits import risks
        xy=np.zeros((81,134,2))
        xy[:,[10,13]]=np.nan
        self.assertTrue(risks('Lower the hands to waist height.',xy,1,5))
        self.assertFalse(risks('Lower the hands.',xy,1,5))

    def test_optional_block(self):
        from dance_pe.model import InspectionError
        h=[dict(f=[6,8],region='feet',signal='test')]
        with patch.object(probes,'view',return_value=[]),patch.object(probes,'ask',side_effect=InspectionError()):
            r=probes.probe([],Path('.'),np.ones((81,134,2)),h)
        self.assertEqual(r[0]['fact'],'unavailable')

    def test_flat_claim(self):
        from dance_pe.limits import risks
        self.assertTrue(risks('Hold both feet flat.',np.zeros((81,134,2)),0,1))

    def test_foot_review(self):
        from dance_pe.limits import foot_review_flags
        obs=[dict(f=[9,10],text='The screen-right foot lifts to the side.')]
        e=dict(f=[9,12],text='Lift the screen-left foot. Lift it again and release it.')
        self.assertEqual(len(foot_review_flags(e,obs)),2)
        self.assertFalse(foot_review_flags(dict(e,f=[11,20]),obs))
        self.assertFalse(foot_review_flags(dict(e,text='Raise the screen-right foot.'),obs))
        self.assertFalse(foot_review_flags(dict(e,text='Raise the screen-left hand.'),obs))
        self.assertFalse(foot_review_flags(dict(e,text='Raise the arm and lift the rear heel.'),[]))

    def test_translation_split(self):
        events=[dict(f=[0,1],text='Raise both arms.'),dict(f=[2,3],text='Lower the arms.')]
        def mock(folder,stage,prompt,validate):
            values={'zh':[[0,'抬起双臂'],[1]],'zha':[[0,'抬起双臂']],'zhb':[[0,'放下双臂']]}
            return validate(dict(lines=values[stage]))
        with patch.object(editor,'ask',side_effect=mock) as call:
            zh=editor.translate(Path('.'),events)
        self.assertEqual([x['f'] for x in zh],[[0,1],[2,3]])
        self.assertEqual(zh[1]['text'],'放下双臂')
        self.assertEqual(call.call_count,3)

    def test_crop_decline_scope(self):
        from dance_pe.model import InspectionError
        missing=[]
        with patch.object(pipeline,'windows',return_value=[('feet',5,9)]),patch.object(pipeline,'region',return_value=(0,0,90,90)),patch.object(pipeline,'view',return_value=[]),patch.object(pipeline,'ask',side_effect=InspectionError()) as call:
            self.assertEqual(pipeline.local([],Path('.'),None,[],missing),[])
            self.assertEqual(call.call_count,1)
        events=[dict(f=f,flags=[]) for f in [[0,4],[5,7],[8,9],[10,13]]]
        pipeline.flag_unavailable(events,missing)
        self.assertEqual([bool(e['flags']) for e in events],[False,True,True,False])
        with patch.object(vision,'view',return_value=[]),patch.object(vision,'ask',side_effect=InspectionError()):
            with self.assertRaises(InspectionError):
                vision.observe([],Path('.'))

    def test_long_translation_early_split(self):
        events=[dict(f=[i,i],text='Raise an arm.') for i in range(16)]
        def mock(folder,stage,prompt,validate):
            if stage=='zh':
                return validate({'lines':[[0,'抬手'],[1]]})
            return validate({'lines':[[j,'抬手'] for j in range(8)]})
        with patch.object(editor,'ask',side_effect=mock) as call:
            zh=editor.translate(Path('.'),events)
        self.assertEqual([x['f'] for x in zh],[x['f'] for x in events])
        self.assertEqual(call.call_count,3)
