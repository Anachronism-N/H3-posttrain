"""Measure matched thinking on/off windows on a self-hosted service.
Only timings and numerical usage leave the process. No answer text is stored.
"""
import argparse
import base64
import json
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen
from urllib.parse import urlsplit
import os
from . import model, vision
from .lite2 import BANDS


def stream(lines, start, clock=perf_counter):
    first_reason = first_text = None
    usage = {}
    terminal = None
    for line in lines:
        if not line.startswith(b'data:'):
            continue
        data = line[5:].strip()
        if data == b'[DONE]':
            break
        packet = json.loads(data)
        elapsed = clock() - start
        if packet.get('usage'):
            usage = packet['usage']
        if not packet.get('choices'):
            continue
        c = packet['choices'][0]
        delta = c.get('delta') or {}
        if first_reason is None and (delta.get('reasoning_content') or delta.get('reasoning')):
            first_reason = elapsed
        if first_text is None and delta.get('content'):
            first_text = elapsed
        terminal = c.get('finish_reason') or terminal
    end = clock() - start
    if first_text is None or terminal != 'stop':
        raise ValueError('Incomplete stream or empty answer')
    extra = usage.get('completion_tokens_details') or {}
    span = None if first_reason is None else first_text - first_reason
    return dict(elapsed_s=end, first_reasoning_s=first_reason, first_answer_s=first_text,
                observed_reasoning_span_s=span, output_tokens=usage.get('completion_tokens'),
                reasoning_tokens=extra.get('reasoning_tokens'))


def ask(content, think):
    args = dict(model=model.NAME, temperature=.1, max_tokens=8200, stream=True,
                messages=[dict(role='user', content=content)], response_format={'type':'json_object'},
                stream_options=dict(include_usage=True), chat_template_kwargs=dict(enable_thinking=think))
    headers = {'Content-Type':'application/json'}
    if os.environ.get('PE_LOCAL_KEY'):
        headers['Authorization'] = 'Bearer '+os.environ['PE_LOCAL_KEY']
    request = Request(model.ENDPOINT + '/chat/completions', data=model.encode(args).encode(), headers=headers)
    t = perf_counter()
    with urlopen(request, timeout=240) as rsp:
        return stream(rsp, t)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Finished direct --lite2 run')
    parser.add_argument('--videos', type=Path, required=True, help='Original ID.mp4 directory')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=6, help='Number of pairs, one window per clip')
    args = parser.parse_args()
    host = urlsplit(model.ENDPOINT).hostname or ''
    if not os.environ.get('PE_BASE_URL') or 'aliyuncs.com' in host or not host or args.limit < 1:
        parser.error('Specify a self-hosted PE_BASE_URL and a positive limit')
    paths = sorted((args.run/'data').glob('*/final.json'))
    if not paths:
        parser.error('No completed clips')
    import hashlib
    with args.out.open('x', encoding='utf8') as dest:
        for i, path in enumerate(paths[:args.limit]):
            r = json.loads(path.read_text())
            if r['pe'] != 'lite-2' or r['id'] != path.parent.name:
                raise ValueError('Use an unmodified direct Lite 2 result')
            vid = args.videos/(r['id']+'.mp4')
            if hashlib.sha256(vid.read_bytes()).hexdigest() != r['video_sha256']:
                raise ValueError('Video hash mismatch')
            a,b = BANDS[i%len(BANDS)]
            receipts = json.loads((path.parent/'receipts.json').read_text())
            files = [x['path'] for x in receipts if x['path'].startswith('v2fuse'+str(a)+'-')]
            if not files or Path(files[0]).name != files[0]:
                raise ValueError('Missing or invalid request path')
            q = json.loads((path.parent/'calls'/files[0]).read_text())['prompt']
            content = [dict(type='text', text=q)]
            for im in vision.view(vision.decode(vid), a-2, b+2, width=400):
                url = 'data:image/jpeg;base64,'+base64.b64encode(im).decode()
                content.append(dict(type='image_url', image_url={'url':url}))
            for enabled in ((True, False) if i%2==0 else (False, True)):
                item = dict(pair=i, first=a, thinking_requested=enabled, **ask(content, enabled))
                print(model.encode(item), file=dest, flush=True)


if __name__=='__main__':
    main()
