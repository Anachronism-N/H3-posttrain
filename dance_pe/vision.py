"""81 consecutive frames, inclusive 0-based timestamps. No audio sent to the model."""
import io
import os
import re
import subprocess
from PIL import Image, ImageDraw
from .model import ask
from .execution import ordered


def decode(path):
    raw=subprocess.check_output([os.environ.get('FFMPEG','ffmpeg'),'-nostdin','-v','error','-xerror','-i',str(path),
           '-map','0:v:0','-an','-vf','fps=16','-frames:v','82','-pix_fmt','rgb24','-f','rawvideo','-'])
    n=704*1280*3
    if len(raw)!=81*n:
        raise ValueError('Expected normalized 704x1280 with exactly 81 frames at 16 fps')
    return [Image.frombytes('RGB',(704,1280),raw[i*n:(i+1)*n]) for i in range(81)]


def jpeg(image):
    buf=io.BytesIO()
    image.save(buf,format='JPEG',quality=92)
    return buf.getvalue()


def view(frames,a,b,crop=None,width=330):
    images=[]
    for i in range(max(a,0),min(80,b)+1):
        im=frames[i]
        if crop is not None:
            im=im.crop(crop)
        h=round(im.height*width/im.width)
        card=Image.new('RGB',(width,h+24),'#152633')
        card.paste(im.resize((width,h),Image.Resampling.LANCZOS),(0,24))
        ImageDraw.Draw(card).text((5,2),f'F{i:02}     L <                    > R',font_size=17,fill='white')
        images.append(jpeg(card))
    return images


def sentence(t):
    if not isinstance(t,str) or len(t.strip())<4 or re.search(r'[\u4e00-\u9fff]|\[\d|\b[ex]\d{4}\b',t):
        raise ValueError('English only. No IDs, tags or frame numbers in prose')
    return t.strip()


def interval(f,a=0,b=80):
    if not (isinstance(f,list) and len(f)==2 and all(type(i)==int for i in f) and a<=f[0]<=f[1]<=b):
        raise ValueError(f'Each f must be two increasing inclusive integers within {a}..{b}')
    return f


def observed(x,a,b):
    return [dict(f=interval(e['f'],a,b),text=sentence(e['text'])) for e in x['events']]


BLIND="""Study consecutive numbered RGB frames of a dance at 16 fps. No text or pose labels are available.
Your job is to record distinct visible changes, including very short actions. Track the main dancer.
For each change give its tight inclusive frame interval. Report separate repetitions with the release
between them. When two things move together, describe both. Check the lower body first (steps, toe vs
heel, knee flexion and release, crossing), then hips, trunk, facing, head, elbows, wrist paths, hand
positions near body landmarks, finger direction and clearly readable hand shapes. A tiny change is
worth reporting if distinct. Distinguish holding a position from arriving at it. A partly hidden limb
is not evidence for contact, weight, palm orientation, or a step. Use screen-left and screen-right
as seen by the viewer, never anatomical guesses. Distinguish pointing fingers from facing palms.
Return only {"events":[{"f":[start,end],"text":"One short English observation."}]}.
The extra surrounding frames give context. Report actions in the requested interval only and clip
their bounds to it. Do not force a new change if a pose continues. """


def observe(frames,folder):
    def window(a):
        b=a+8
        q=BLIND+f'Requested interval F{a} through F{b}.'
        return ask(folder,f'watch{a:02}',q,view(frames,a-2,b+2),lambda x:observed(x,a,b))
    return [e for group in ordered(window, range(0,81,9)) for e in group]
