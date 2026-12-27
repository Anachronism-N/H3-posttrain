"""Keep proposal direction out of the model input. This creates a queue, not a verdict."""
import json
from pathlib import Path
import sys

def export(windows, output):
    n=0
    with Path(windows).open(encoding='utf8') as data, Path(output).open('x',encoding='utf8') as out:
        for row in map(json.loads,data):
            for i,ev in enumerate(row['windows']):
                a,b=ev['first'],ev['last']
                task={'ankle_gap_increases':'foot_spacing', 'ankle_gap_decreases':'foot_spacing',
                      'wrist_below_shoulders_to_above_eyes':'wrist_height'}[ev['candidate']]
                task_row=dict(key=f"{row['id']}-{i:02d}",id=row['id'],video_sha256=row['video_sha256'],
                              FIRST=a,LAST=b,TASK=task,frames=list(range(max(0,a-4),min(81,b+5))))
                out.write(json.dumps(task_row)+'\n')
                n+=1
    return n

if __name__=='__main__':
    print(export(*sys.argv[1:]))
