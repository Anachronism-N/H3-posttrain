"""One model throughout. Cache by request contents; no tokens or base64 in receipts."""
import base64
from .execution import RECEIPTS, POLICY, timed_attempt, http_slot
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.error
import urllib.request

MODEL = 'qwen3.8-flash'
CLOUD = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
ENDPOINT = os.environ.get('PE_BASE_URL', CLOUD).rstrip('/')
NAME = os.environ.get('PE_MODEL', MODEL)


def encode(x):
    return json.dumps(x, ensure_ascii=False, separators=(',',':'), allow_nan=False)


def save(path,obj):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,mode='w',encoding='utf8') as f:
        f.write(encode(obj))
    os.replace(f.name,path)


class InspectionError(RuntimeError):
    pass


def ask(folder,stage,prompt,images=(),validate=lambda x:x,think=False):
    think = POLICY.get().thinking(stage, think)
    content = [dict(type='text',text='Return valid JSON. '+prompt)]
    for image in images:
        url = 'data:image/jpeg;base64,'+base64.b64encode(image).decode()
        content.append(dict(type='image_url',image_url={'url':url}))
    body = dict(model=NAME,temperature=.1,max_tokens=8200 if think else 4800,
                response_format={'type':'json_object'},messages=[dict(role='user',content=content)])
    if ENDPOINT==CLOUD:
        body['enable_thinking']=think
        if think:
            body['thinking_budget']=3300
    else:
        body['chat_template_kwargs']={'enable_thinking':think}
    token = os.environ.get('DASHSCOPE_API_KEY' if ENDPOINT==CLOUD else 'PE_LOCAL_KEY','')
    headers = {'Content-Type':'application/json'}
    if token:
        headers['Authorization']='Bearer '+token
    for attempt in range(4):
        data = encode(body).encode()
        key = hashlib.sha256(ENDPOINT.encode()+data).hexdigest()
        path = folder/'calls'/f'{stage}-{key[:18]}.json'
        if RECEIPTS.get() is not None:RECEIPTS.get().append(path.name)
        with timed_attempt(stage, path):
            if path.with_suffix('.blocked').exists():
                raise InspectionError('Inspection declined '+stage)
            if path.exists():
                packet = json.loads(path.read_text())
                if packet['sha256'] != key:
                    raise ValueError('cache mismatch')
            else:
                if os.getenv('PE_OFFLINE')=='1':
                    raise RuntimeError('cache miss '+stage)
                if ENDPOINT==CLOUD and not token:
                    raise RuntimeError('Set DASHSCOPE_API_KEY or use PE_BASE_URL for a private server')
                req=urllib.request.Request(ENDPOINT+'/chat/completions',data=data,headers=headers)
                try:
                    with http_slot(), urllib.request.urlopen(req,timeout=240) as rsp:
                        answer=json.load(rsp)
                    choice=answer['choices'][0]
                    packet=dict(stage=stage,sha256=key,model=answer.get('model',NAME),usage=answer.get('usage'),
                                answer=choice['message']['content'],finish=choice.get('finish_reason'),
                                prompt=content[0]['text'])
                    save(path,packet)
                except urllib.error.HTTPError as e:
                    if e.code<500 and e.code not in (429,408):
                        msg=e.read().decode(errors='replace')[:500]
                        if 'data_inspection_failed' in msg:
                            save(path.with_suffix('.blocked'),dict(stage=stage,sha256=key))
                            raise InspectionError('Inspection declined '+stage) from None
                        raise RuntimeError(f'HTTP {e.code} at {stage}') from None
                    time.sleep(2**attempt)
                    continue
                except (OSError,ValueError):
                    time.sleep(2**attempt)
                    continue
            try:
                result=json.loads(packet['answer'])
                return validate(result)
            except (ValueError,KeyError,IndexError,TypeError,AttributeError) as exc:
                if attempt==3:
                    raise ValueError(f'{stage}: {exc}') from None
                content[0]['text']+='\nRegenerate the complete JSON. Fix this schema error: '+str(exc)[:120]
    raise RuntimeError('No response for '+stage)
