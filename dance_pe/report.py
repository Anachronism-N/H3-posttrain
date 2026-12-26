"""Build a local, portable review site for a selected subset. No external services."""
import argparse
import json
from pathlib import Path
import shutil


def build(root,videos,ids,old=None):
    prior={}
    if old:
        prior={r['id']:r['events'] for r in map(json.loads,old.read_text().splitlines())}
    (root/'media').mkdir(exist_ok=True)
    bundle=[]
    for label,uid in ids:
        from .batch import check_uid
        check_uid(uid)
        folder=root/'data'/uid
        def load(stem):
            return json.loads((folder/(stem+'.json')).read_text())
        r=load('final')
        item=dict(id=uid,label=label,events=r['events'],caption=r['caption'],old=prior.get(uid,[]))
        for k in ['ms','draft','review','watch','detail','focus','stills','polished','zh']:
            item[k]=load(k) if (folder/(k+'.json')).is_file() else []
        # Only show time overlap. No implied attribution.
        item['focus']+=item['stills']
        bundle.append(item)
        p=videos/(uid+'.mp4')
        dest=root/'media'/p.name
        if p.resolve()!=dest.resolve():
            shutil.copyfile(p,dest)
    html=Path(__file__).with_name('review.html').read_text()
    (root/'index.html').write_text(html.replace('__DATA__',json.dumps(bundle,ensure_ascii=False).replace('<','\\u003c')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('videos',type=Path)
    p.add_argument('ids',nargs='+')
    p.add_argument('--old',type=Path)
    args=p.parse_args()
    build(args.root,args.videos,[(f'{i+1:02}',uid) for i,uid in enumerate(args.ids)],args.old)
