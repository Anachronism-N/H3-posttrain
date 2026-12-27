import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from dance_pe import lite2, vision


class TestLite2(unittest.TestCase):
    def test_shoulder_map(self):
        x=np.full((81,134,2),np.nan)
        x[:,2,0],x[:,5,0]=160,350
        self.assertEqual(lite2.screen_map(x,1,11)[('right','arm')],'screen-left')
        x[11,2,0]=450
        self.assertFalse(lite2.screen_map(x,1,11))
        self.assertEqual(lite2.screen_map(x,1,10)[('left','arm')],'screen-right')

    def test_projected(self):
        x=np.full((81,134,2),np.nan)
        ms=[dict(f=[2,16],text='The right wrist moves screen-left relative to its shoulder.',flags=[])]
        self.assertEqual(lite2.projected(ms,x,0,13)[0][1],'The one wrist moves screen-left relative to its shoulder.')
        x[:,2,0],x[:,5,0]=451,270
        self.assertIn('screen-right wrist', lite2.projected(ms,x,0,13)[0][1])
        self.assertEqual(lite2.projected(ms,x,27,40),[])

    def test_fusion_closed(self):
        text='Lift the screen-right wrist to the chin.'
        for change in ['left','high','side']:
            self.assertEqual(lite2.guarded({'text':text},text.replace('right',change)),text)
        self.assertEqual(lite2.guarded({'text':text},'Lift both wrists to the chin.'),text)

    def test_all_windows(self):
        case=dict(id='pilot',split='train',fps=16,frame_count=81,events=[],extra=[],video_sha256='v',pose_sha256='p')
        p=dict(xy=np.zeros((81,134,2)),valid=np.zeros((81,134)),score=np.zeros((81,134)))
        called=[]
        def test_call(folder,stage,q,images=(),validate=None,think=False):
            called.append((stage,len(images),think))
            if stage=='v2edit':
                return validate(dict(lines=[[i,'Turn toward screen-right.'] for i in range(6)]))
            a=int(''.join(k for k in stage if k.isdigit())[1:])
            b=dict(lite2.BANDS)[a]
            if 'fuse' not in stage:
                self.assertNotIn('MotionScript',q)
                self.assertEqual(len(images),b-a+1)
            return validate(dict(events=[dict(f=[a,b],text='Turn toward screen-left.')]))
        with tempfile.TemporaryDirectory() as d,patch.object(lite2.model,'ask',side_effect=test_call), \
              patch.object(vision,'view',side_effect=lambda f,a,b,**kw:list(range(max(a,0),min(b,80)+1))):
            folder=Path(d)
            notes=lite2.observe([],folder)
            result=lite2.generate(case,p,folder,[],notes)
            self.assertEqual(len(called),19)
            self.assertEqual(sum(t for _,_,t in called),0)
            self.assertEqual(max(n for _,n,_ in called),18)
            self.assertEqual(len(result['events']),6)
            self.assertEqual(result['caption'].count('screen-left'),6)
            self.assertTrue(all(len(e['blind'])==2 for e in result['events']))
            self.assertEqual([i for e in result['events'] for i in range(e['f'][0],e['f'][1]+1)],list(range(81)))

    def test_stream_numeric_only(self):
        from dance_pe.lite2_benchmark import stream
        lines=[b'data: {"choices":[{"delta":{"reasoning_content":"hidden"}}]}',
               b'data: {"choices":[{"delta":{"content":"response"},"finish_reason":"stop"}]}',
               b'data: {"usage":{"completion_tokens":15,"completion_tokens_details":{"reasoning_tokens":10}}}',
               b'data: [DONE]']
        t=iter([1,4,5,5])
        r=stream(lines,0,lambda:next(t))
        self.assertEqual(r['reasoning_tokens'],10)
        self.assertEqual(r['observed_reasoning_span_s'],3)
        self.assertNotIn('hidden',str(r))
        with self.assertRaises(ValueError):
            stream([],0)

    def test_no_http_fallback(self):
        with patch.object(vision,'view',return_value=[]), patch.object(lite2.model,'ask',side_effect=RuntimeError('HTTP'))as ask:
            with self.assertRaises(RuntimeError):
                lite2.fuse([],None,[],[],np.full((81,134,2),np.nan),[],True)
            self.assertEqual(ask.call_count,1)

    def test_schema_fallback(self):
        def fake(folder,stage,prompt,images,validate,think=False):
            a=int(stage[6:])
            if think:raise ValueError(stage+': bad output schema')
            return validate(dict(events=[dict(f=[a,dict(lite2.BANDS)[a]],text='Stand tall.')]))
        with patch.object(vision,'view',return_value=[]),patch.object(lite2.model,'ask',side_effect=fake):
            rows,audit=lite2.fuse([],None,[],[],np.full((81,134,2),np.nan),[],True)
            self.assertEqual(len(rows),6)
            self.assertTrue(all('fallback' in p for p in audit))

    def test_surface(self):
        from dance_pe.lite2_export import clean
        inp={'pe':'lite-2','events':[{'text':"Raise the screen-right hand (performer's left) by F35.",
             'flags':[], 'f':[32,35]}, {'text':'Lift the left leg.', 'flags':[], 'f':[36,37]}], 'qc':{}}
        new=clean(inp)
        self.assertEqual(new['caption'],'Raise the screen-right hand. Lift the left leg.')
        self.assertEqual(new['events'][0]['f'],[32,35])
        self.assertEqual(new['qc']['flagged_intervals'],1)
        self.assertIn('F35',inp['events'][0]['text'])
        self.assertFalse(inp['events'][1]['flags'])
