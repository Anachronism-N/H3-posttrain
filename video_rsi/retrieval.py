"""Counterfactual diagnostic. Withhold the dancer, style, timing and pose metadata."""
from pathlib import Path
import json
import re
from .rgb import ask,sheets

INSTRUCTIONS = """Which choreography most closely matches this one 81-frame dance? Read all frames in order.
Descriptions can be noisy. All directions are screen-relative. Check the first distinctive motion,
the middle transition including any repetitions, and the last motion. Verify knee and wrist paths,
not generic dance style. Read whole alternatives to resolve pronouns. For each alternative give
one specific match or mismatch grounded in short numbered frame ranges. Do not reward fluency.
Return JSON {"evidence":["A ...","B ...","C ..."],"best":"A"} with best A, B, C or ? if indeterminate.
"""


def retrieve(video,choices,cache):
    if len(choices)!=3:
        raise ValueError('Requires exactly three alternatives')
    imgs = list(sheets(video))
    votes = []
    for i in range(3):
        ids = [(i+j)%3 for j in range(3)]
        q = {label:re.sub(r'^Dance style:[^\n]*\n','',choices[k])
             for label,k in zip('ABC',ids)}
        r = ask(INSTRUCTIONS+json.dumps(q),Path(f'{cache}-{i}.json'),imgs)
        answer = r['best']
        if answer not in ('A','B','C','?'):
            raise ValueError('Invalid choice')
        votes.append(None if answer=='?' else ids['ABC'.index(answer)])
    return dict(votes=votes,unanimous=votes[0] if len(set(votes))==1 else None)


def pilot(bundle,videos,out):
    from .rollout import records
    from concurrent.futures import ThreadPoolExecutor
    rows = records(Path(bundle),3)
    choices = [r['motion_caption'] for r in rows]
    def run(i):
        return retrieve(Path(videos)/(rows[i]['id']+'.mp4'),choices,Path(out)/f'retrieval/{i}')
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(run,range(3)))
    (Path(out)/'retrieval.json').write_text(json.dumps(results,indent=2))
    print(results)
