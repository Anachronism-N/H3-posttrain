"""Optional display-only cleanup of timing references and redundant anatomical asides.
Retain frame ranges, the complete raw record and every motion word outside the asides.
"""
import argparse
import copy
import json
from pathlib import Path
import re
from .model import encode

FRAME = re.compile(r'\s+(?:around|by|at|near|in) F\d{1,2}(?:[-–]F?\d{1,2})?\b')
ASIDE = re.compile(r"\s*\((?:dancer|performer)['’]s (?:left|right)\)", re.I)
BARE = re.compile(r'(?<!screen-)\b(left|right)\s+(hand|foot|arm|leg|knee|fist|wrist|ankle|heel|shoulder|elbow)\b', re.I)


def clean(row):
    if row['pe'] not in ('lite-2','lite-2-thinking','lite-2.1'):
        raise ValueError('Expected a Lite 2 raw record')
    new = copy.deepcopy(row)
    new.pop('signature',None)
    for cue in new['events']:
        text = cue['text']
        surface = ASIDE.sub('',FRAME.sub('',text))
        if text != surface:
            cue['before_cleanup'] = text
        cue['text'] = surface
        if BARE.search(surface):
            cue['flags'].append('side reference may be anatomical')
        if re.search(r'\bF\d+\b',surface):
            cue['flags'].append('remaining frame reference')
    new['caption'] = ' '.join(e['text'] for e in new['events'] if e.get('include_in_caption',True))
    new['qc']['flagged_intervals'] = sum(bool(c['flags']) for c in new['events'])
    new['surface_cleanup'] = True
    return new


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    with a.source.open(encoding='utf8') as src,a.dest.open('x',encoding='utf8') as dst:
        for line in src:
            if line.strip():
                print(encode(clean(json.loads(line))),file=dst)

if __name__=='__main__':
    main()
