"""Offline, anonymous three-way H3 comparison. Preflight shows input and grids only."""
import base64
import json
import random
import sys
from pathlib import Path
from .rollout import grid,h3
import numpy as np


def build(root):
    rows = h3.read_json(root/'inputs.json')
    plan = h3.read_json(root/'plan.json')
    ready = (root/'generated/run_complete.json').is_file()
    data = []
    for row in rows:
        uid = row['id']
        beats = row['beats_s']
        case = dict(caption=row['motion_caption'],id=uid,beats=beats)
        if ready:
            audit = h3.read_json(root/f'generated/{uid}.audit.json')
            case['samples'] = []
            for seed in plan['seeds']:
                items = [dict(file=s['video'],mode=s['control']['mode'])
                         for s in audit['group']['samples'] if s['seed']==seed]
                if len(items)!=3:
                    raise ValueError('Missing trial')
                random.Random(f'{uid}-{seed}').shuffle(items)
                case['samples'].append(items)
        else:
            case['image'] = base64.b64encode(Path(row['image_path']).read_bytes()).decode()
        t = np.r_[0,np.resize([1,4,4,4,4],36).cumsum()]*5/3
        case['clock'] = [(t/40).tolist(),((grid(t,beats,'beat',plan['strength'])-t)*25).tolist()]
        data.append(case)
    raw = json.dumps(dict(rows=data,seeds=plan['seeds'],ready=ready)).replace('<','\\u003c')
    (root/'review.html').write_text(PAGE.replace('__DATA__',raw),encoding='utf8')


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>舞蹈生成 · 时序对照</title><style>
body{background:#f2f4ef;color:#123333;font:16px/1.55 system-ui;margin:0 auto;padding:3vw;max-width:1110px}
small{letter-spacing:2px;font-weight:700}h1{font-size:clamp(24px,3vw,36px);margin:8px 0}
button,select{font:inherit;padding:7px 14px;border-radius:8px;background:#fff;color:inherit;border:1px solid #c8d4d2;margin:4px}
button{cursor:pointer}button:first-child{background:#125654;color:white}
section{display:grid;gap:14px;grid-template-columns:repeat(3,1fr);margin:17px 0}
article{background:white;border-radius:14px;padding:16px;min-width:0}
img,video{width:100%;max-height:53vh;object-fit:contain;background:#112524;border-radius:10px}
h3{margin:4px 0 10px}p{white-space:pre-line;margin:8px 0}#line{position:relative;height:34px;background:#19393a;border-radius:6px;margin:12px 0}
i{position:absolute;top:0;height:100%;width:2px;background:#63dbbc}i#playhead{background:#ffb35a;width:4px}
#plot{display:block;width:100%;height:auto}#info{color:#526464}
@media(max-width:720px){section{gap:4px}article{padding:6px}section.pre{display:block}body{font-size:14px}}
</style>
<small>M2D　/　H3　·　STAGE 02</small>
<h1 id="heading"></h1><div id="info"></div>
<div><select id="case"></select><select id="seed"></select><span id="id"></span></div>
<section id="clips"></section>
<div id="line"></div>
<div id="buttons"><button id="play">同步播放</button><button id="back">−1 帧</button><button id="next">+1 帧</button>
<button id="speed">慢放</button><button id="reveal">查看条件</button> <span id="time"></span></div>
<article id="words"></article><script>
const D=__DATA__, el=id=>document.getElementById(id);
let vs=[],shown=false,playing=false,items=[],rate=1;
el('case').innerHTML=D.rows.map((r,i)=>'<option value="'+i+'">样本 '+(i+1)+'</option>').join('');
el('seed').innerHTML=D.seeds.map((s,i)=>'<option value="'+i+'">种子 '+s+'</option>').join('');
el('heading').textContent=D.ready?'同一编舞，三种时钟':'H3 生成前检查';
el('info').textContent=D.ready?'先比较动作、卡点和画面自然度，再揭示条件。绿色竖线为音乐拍点，点击时间轴定位。':
'仅展示真实输入首帧和计划施加的时钟偏移。尚无生成视频。共 '+D.rows.length*D.seeds.length*3+' 条采样任务。';
for(const id of ['buttons','seed']) el(id).hidden=!D.ready;
function pause(){vs.forEach(v=>v.pause());playing=false;el('play').textContent='同步播放'}
function seek(t){t=Math.max(0,Math.min(123/24,t));vs.forEach(v=>v.currentTime=t)}
function labels(){vs.forEach((v,i)=>v.previousElementSibling.textContent='ABC'[i]+(shown?' · '+({native:'原始',beat:'正拍',half:'半拍'})[items[i].mode]:''));el('reveal').textContent=shown?'隐藏条件':'查看条件'}
function render(){pause();shown=false;
const r=D.rows[+el('case').value];el('id').textContent=r.id;
el('line').innerHTML=r.beats.map(t=>'<i style="left:'+t/5.16667*100+'%"></i>').join('')+'<i id="playhead"></i>';
el('words').textContent=r.caption;
const c=el('clips');if(!D.ready){
el('playhead').hidden=true;c.className='pre';
let [x,y]=r.clock;
let path=sign=>x.map((t,i)=>(i?'L':'M')+(t*130+12)+','+(105-sign*y[i]*1.6)).join(' ');
c.innerHTML='<article><h3>参考首帧</h3><img src="data:image/png;base64,'+r.image+'"></article>'+
'<article style="grid-column:span 2"><h3>目标视频的时间位置偏移</h3><p>绿色为正拍，橙色为半拍，灰色为原始时钟。横轴为秒，纵轴为位置偏移。</p>'+
'<svg id="plot" viewBox="0 0 700 238">'+r.beats.map(t=>'<path d="M'+(12+t*130)+' 5v200" stroke="#d8e4df"/>').join('')+
'<path stroke="#7a8584" d="M12 105h650"/><path stroke="#0b846e" fill="none" stroke-width="3" d="'+path(1)+'"/><path stroke="#cd692b" stroke-width="3" fill="none" d="'+path(-1)+'"/>'+
[0,1,2,3,4,5].map(t=>'<text x="'+(12+t*130)+'" y="230">'+t+'s</text>').join('')+'</svg><p>37 个时间位置 · 最大绝对偏移 '+Math.max(...y.map(Math.abs)).toFixed(1)+' 毫秒</p><p>下方绿色竖线为原曲拍点。位置偏移是输入控制量，实际动作时机仍需测量。</p></article>';return}
items=r.samples[+el('seed').value];
c.innerHTML=items.map(()=>'<article><h3></h3><video muted playsinline preload="auto"></video></article>').join('');
vs=Array.from(c.querySelectorAll('video'));vs.forEach((v,i)=>{v.src='generated/'+items[i].file;v.playbackRate=rate});labels()}
el('case').onchange=el('seed').onchange=render;
el('play').onclick=async()=>{if(playing)return pause();if(vs[0].ended)seek(0);playing=true;el('play').textContent='暂停';try{await Promise.all(vs.map(v=>v.play()))}catch{pause()}};
el('reveal').onclick=()=>{shown=!shown;labels()};
el('line').onclick=e=>{if(D.ready){pause();seek((e.clientX-el('line').getBoundingClientRect().x)/el('line').clientWidth*124/24)}};
el('back').onclick=()=>{pause();seek(vs[0].currentTime-1/24)};
el('next').onclick=()=>{pause();seek(vs[0].currentTime+1/24)};
el('speed').onclick=()=>{rate=rate==1?.5:1;vs.forEach(v=>v.playbackRate=rate);el('speed').textContent=rate==1?'慢放':'正常速度'};
function tick(){if(vs.length){const t=vs[0].currentTime;if(vs[0].ended)pause();if(playing)vs.slice(1).forEach(v=>{if(Math.abs(v.currentTime-t)>.065)v.currentTime=t});
el('playhead').style.left=t*24/124*100+'%';el('time').textContent=t.toFixed(2)+' s'}requestAnimationFrame(tick)}
render();tick()</script></html>"""

if __name__=='__main__':
    build(Path(sys.argv[1]))
