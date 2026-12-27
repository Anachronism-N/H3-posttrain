"""Historical pilot only. Production PE uses 16 fps throughout.
add() expects an original pose NPZ. windows() expects the pilot event/ranges format.
"""
import numpy as np

def add(p):
 xy=p['xy'];x,y=xy.transpose(2,0,1);good=p['valid'].astype(bool)&(p['score']>=.45)&(x>=0)&(x<704)&(y>=0)&(y<1280)
 width=np.linalg.norm(xy[:,5]-xy[:,2],axis=1)
 ref=good[:,2]&good[:,5]&(width>40)
 if ref.sum()<12:return []
 s=float(np.median(width[ref])); out=[]
 def rule(txt,part,joints,val,lower,upper):
  mask=good[:,joints].all(1)&(val>=lower)&(val<=upper)&ref
  for a,b in np.diff(np.r_[0,mask,0]).nonzero()[0].reshape(-1,2):
   if b-a<5: continue
   out.append(dict(id='p%04d'%len(out),track=part,text=txt,ranges=[[int(a),int(b)-1]],risk=True,flags=['2D_candidate'],evidence=dict(joints=joints,shoulder_px=round(s,2),bounds=[lower,upper],values=np.round(val[a:b].astype(float),3).tolist())))
 for j,side in [(4,'右'),(7,'左')]:
  rule(side+'腕在鼻尖附近',side+'臂',[j,0],np.linalg.norm(xy[:,j]-xy[:,0],axis=1)/s,0,.45)
  rule(side+'腕明显高于眼线',side+'臂',[j,14,15],((y[:,14]+y[:,15])/2-y[:,j])/s,.34,3)
 rule('两腕在画面中靠近','双臂',[4,7],np.linalg.norm(xy[:,4]-xy[:,7],axis=1)/s,0,.32)
 rule('两腕在画面中左右交错','双臂',[4,7,2,5],(x[:,4]-x[:,7])*np.sign(x[:,5]-x[:,2])/s,.13,3)
 rule('两食指尖在画面中靠近','双手',[100,121],np.linalg.norm(xy[:,100]-xy[:,121],axis=1)/s,0,.12)
 for sign,side in [(1,'右'),(-1,'左')]:
  rule('肩中心相对髋中心偏向画面'+side,'躯干',[2,5,8,11],sign*(x[:,2]+x[:,5]-x[:,8]-x[:,11])/(2*s),.32,1.6)
  rule('画面'+side+'侧肩更高','肩线',[2,5],sign*np.sign(x[:,5]-x[:,2])*(y[:,2]-y[:,5])/s,.22,1.2)
 return out


def windows(r):
 windows=[]
 for k in range(4):
  group=[e for e in r['events']+r['extra'] if min(3,e['ranges'][0][0]//20)==k]
  if group:
   e=max(group,key=lambda e:(e['risk'],e['id'][0]!='e',e['ranges'][0][1]-e['ranges'][0][0]))
   a,b=e['ranges'][0]
   windows.append([max(a-3,0),min(b+3,80),e['id'],e['text']])
  else:windows.append([k*20,min(80,k*20+20),'','无事件，查遗漏'])
 return windows
