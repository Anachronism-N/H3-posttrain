"""Two wordings of an option-free visual question on the same local inputs."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .contrast import crop
from .rgb import ask,sheets

QUESTION={
    'side':['Trace each wrist from its shoulder. Which shoulder is attached to the higher wrist for most frames?',
            'Of the two shoulders seen from the viewer, identify the one whose arm ends in the higher hand. Follow elbows through crossings.'],
    'direction':['How do both wrists move vertically relative to the shoulders from the first to the last frame?',
                 'Compare the hands at the end to where they were at the beginning, allowing for torso motion. What is the net vertical motion shared by both?']
}
KEYS={'side':['left','right'],'direction':['up','down']}


def score(row,videos,out):
    path=videos/(row['id']+'.mp4')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row['video_sha256']:raise ValueError('Video mismatch')
    images=list(sheets(path))
    kind=row['kind']
    for j,(_,a,b,_) in enumerate(row['windows']):
        pics=crop(images,a,b)
        for k,question in enumerate(QUESTION[kind]):
            prompt="""Read the consecutive numbered frames at 16 fps in chronological order.
Use viewer screen coordinates only. Do not mirror into anatomical labels. """+question+"""
Give one English word for the side or direction, or unknown if unclear. Return JSON
{"observation":"brief visual evidence","answer":"one word"}."""
            ask(prompt,out/'calls'/f"{row['case']}-direct-{j}-{k}.json",pics)
    print(row['case'],flush=True)


def votes(out,r,j):
    ans=[]
    for k in range(2):
        obj=json.loads((out/'calls'/f"{r['case']}-direct-{j}-{k}.json").read_text())
        word=obj['result']['answer'].lower().strip(' .').removeprefix('screen-').removesuffix('wards').removesuffix('ward')
        ans.append(KEYS[r['kind']].index(word) if word in KEYS[r['kind']] else -1)
    return ans


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--videos',type=Path,required=True)
    args=p.parse_args()
    rows=json.loads((args.out/'pairs.json').read_text())
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda row:score(row,args.videos,args.out),rows))
