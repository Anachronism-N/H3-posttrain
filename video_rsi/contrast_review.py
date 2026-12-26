"""Render local, synchronized action checks. No credentials or request payloads."""
import csv
import json
import argparse
from pathlib import Path
from .contrast import ALTS
from .direct import votes


def build(out):
    pairs=json.loads((out/'pairs.json').read_text())
    ab=list(csv.DictReader((out/'results.csv').open(encoding='utf-8-sig')))
    data=[]
    for r in pairs:
        for j,(_,a,b,t)in enumerate(r['windows']):
            results={'direct':votes(out,r,j)}
            for x in ab:
                if int(x['case'])==r['case'] and int(x['start'])==a:
                    results[x['mode']]=[int(x['first']),int(x['swapped'])]
            data.append(dict(n=r['case'],id=r['id'],kind=r['kind'],target=j,text=t,
                             a=a,b=b,response=results,options=ALTS[r['kind']]))
    summary=[]
    for kind in ('side','direction'):
        subset=[x for x in data if x['kind']==kind]
        for mode in ['full','local','direct']:
            hit=[x['response'][mode]==[x['target']]*2 for x in subset]
            wrong=sum(x['response'][mode]==[1-x['target']]*2 for x in subset)
            summary.append(dict(kind=kind,mode=mode,correct=sum(hit),total=len(hit),
                                stable_wrong=wrong,unstable=len(hit)-sum(hit)-wrong,
                                both=sum(a and b for a,b in zip(hit[::2],hit[1::2]))))
    (out/'all_modes.json').write_text(json.dumps(summary,indent=2))
    (out/'windows.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    template=Path(__file__).with_name('contrast.html').read_text()
    (out/'index.html').write_text(template.replace('__ROWS__',json.dumps(data).replace('</','<\\/')))
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    build(p.parse_args().out)
