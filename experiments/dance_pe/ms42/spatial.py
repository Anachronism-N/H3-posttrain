"""Add image-plane observations. No source-motion ranking or filtering."""
import numpy as np
BASE=[2,5,8,11]

def spans(mask,n):
    if mask.any():
        for a,b in np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2):
            if b-a>=n:yield int(a),int(b-1)

def crossings(y,ok,low,high,maxspan=18):
    # Hysteresis on adjacent pairs. A missing sample breaks continuity.
    pair=ok[1:] & ok[:-1]
    state=((y[1:]>=high)&(y[:-1]>=high)).astype(int)-((y[1:]<=low)&(y[:-1]<=low))
    previous=0
    for i in np.flatnonzero(pair & (state!=0)):
        i=int(i);sign=int(state[i])
        if previous==-sign and i+1-a<=maxspan and ok[a:i+2].all():
            yield a,i+1,sign
        previous=sign;a=i

def spatial(p):
    x=p[:,:,:2].astype(float); score=p[:,:,2]
    valid=p[:,:,3]>0
    ctr=(x[:,2]+x[:,5])/2; hip=(x[:,8]+x[:,11])/2
    L=np.maximum(1,np.linalg.norm(hip-ctr,axis=1))
    z=(x-ctr[:,None,:])/L[:,None,None]
    width=z[:,5,0]-z[:,2,0]
    core=valid[:,BASE].all(1)&(L>=55)&((hip[:,1]-ctr[:,1])>.72*L)
    safe=(np.abs(width)>.25)&(np.abs(width)<1.15)
    q=np.minimum.reduce(score[:,BASE],axis=1)
    # Named DWPose streams. Their labels do not imply anatomical handedness.
    close=valid[:,4]&valid[:,7]&(np.linalg.norm(z[:,4]-z[:,7],axis=1)<.16)
    features=[]
    def add(kind,track,a,b,text,ids,trace,flags=None,unit='torso_length'):
        sl=slice(a,b+1)
        flags=list(flags or ())
        joints=sorted(set(BASE+ids))
        s=score[sl][:,joints];m=np.min(s,axis=1)
        if np.count_nonzero(m>=.47)<.70*len(m) or m.min()<.34:flags.append('weak_joint')
        if not safe[sl].all() or np.ptp(width[sl])>.33:flags.append('view_change')
        if L[sl].max()>1.24*L[sl].min():flags.append('scale_change')
        if any(j in ids for j in [4,7]) and close[sl].any():flags.append('wrist_overlap')
        for j in ids:
            if j in (4,7,10,13):
                axy=x[sl,j]
                if (axy<[15,15]).any() or (axy>[689,1244 if j in (10,13)else 1265]).any():flags.append('crop')
        if np.max(np.linalg.norm(np.diff(z[sl][:,ids],axis=0),axis=2))>.55:flags.append('jump')
        ctx=slice(max(0,a-2),min(81,b+3))
        if kind.startswith('ankle_gap'):
            if not core[ctx].all() or np.ptp(width[ctx])>.25:flags.append('view_context')
            if np.max(abs(z[ctx,10,1]-z[ctx,13,1]))>.32:flags.append('depth_context')
            if np.max(x[ctx][:,[10,13],1])>1215:flags.append('foot_border')
        if kind.startswith('cross_'):
            jnt=ids[0]
            if np.min(np.minimum(x[ctx,jnt,0],704-x[ctx,jnt,0]))<.04*704:flags.append('wrist_border')
            if not valid[sl,jnt-1].all():flags.append('elbow_missing')
            if np.min(np.linalg.norm(z[sl,jnt]-z[sl,jnt-1],axis=1))<.12:flags.append('foreshortened')
        values=trace[sl].tolist()
        features.append(dict(kind=kind,track=track,first=a,last=b,text=text,joints=joints,
            unit=unit,values=values,delta=values[-1]-values[0],min_score=float(m.min()),flags=sorted(set(flags))))
    def hold(kind,track,text,ids,condition,trace,n=5):
        for a,b in spans(condition & core & valid[:,ids].all(1),n):
            add(kind,track,a,b,text,ids,trace)
    # Local endpoints instead of 0.6 on every joint of the full movement.
    for t,j in [('A',4),('B',7)]:
        for ref,js,lbl,margin in [('shoulders',[2,5],'肩线',.15),('eyes',[14,15],'眼线',.12)]:
            y=(x[:,js,1].mean(1)-x[:,j,1])/L
            ok=core&valid[:,j]&valid[:,js].all(1)
            for a,b,sign in crossings(y,ok,-margin,margin):
                flags=[];u=L[a:b+1].mean()
                if sign*(x[a,j,1]-x[b,j,1])<.18*u:flags.append('moving_reference')
                if sign*(z[a,j,1]-z[b,j,1])<.22:flags.append('weak_relative_motion')
                if abs(y[b]-y[a])<.63*np.abs(np.diff(y[a:b+1])).sum():flags.append('reversal')
                if ref=='eyes' and np.ptp(z[a:b+1,js,1].mean(1))>.22:flags.append('head_change')
                add('cross_'+ref+('_up'if sign>0 else '_down'),'arm_'+t,a,b,t+'腕'+('上移越过'if sign>0 else '下移越过')+lbl,[j]+js,y,flags)
        # Sustained wrist height and elbow/hand reach are different attributes.
        hold('outstretched','arm_'+t,t+'臂向侧方展开，腕部接近肩高',[j,j-1],
             (abs(z[:,j,0])>.86)&(abs(z[:,j,1])<.25)&(abs(z[:,j-1,1])<.32)&(z[:,j,0]*z[:,j-1,0]>.46),abs(z[:,j,0]))
    # The sign is purely image-relative. Never label body turns, contact or weight.
    lean=(ctr[:,0]-hip[:,0])/L
    for sign,d,label in [(1,'right','右'),(-1,'left','左')]:
        hold('lean_'+d,'torso','肩部中心相对髋部偏向画面'+label+'侧',BASE,lean*sign>.26,lean)
    for js,part,label,c in [([2,5],'shoulders','肩',.18),([8,11],'hips','髋',.13)]:
        dy=(x[:,js[1],1]-x[:,js[0],1])/L
        for sign,t in [(1,'A'),(-1,'B')]:
            hold(part+'_tilt_'+t,part,t+'侧'+label+'部高于另一侧',js,dy*sign>c,dy,5)
    h=z[:,[4,7],0]; y=z[:,[4,7],1];el=z[:,[3,6],1]
    sep=abs(h[:,0]-h[:,1]);arms=[3,4,6,7]
    hold('arms_high','arms','双腕举过肩部，双肘也高于肩线',arms,(y.max(1)<-.57)&(el.max(1)<-.10),-y.max(1))
    hold('arms_v','arms','双臂斜向上展开',arms,(y.max(1)<-.42)&(el.max(1)<.1)&(h.prod(1)<0)&(abs(h).min(1)>.68),sep)
    hold('arms_out_hold','arms','双臂向两侧平展，腕部接近肩高',arms,(abs(h).min(1)>.84)&(h.prod(1)<0)&(abs(y).max(1)<.28)&(abs(el).max(1)<.32)&((h*z[:,[3,6],0]).min(1)>.42),sep)
    hold('hands_center','arms','双腕在胸前高度、靠近躯干中线的投影区域',[4,7],(abs(h).max(1)<.34)&(y.min(1)>.08)&(y.max(1)<.55),sep)
    hold('arms_low','arms','双腕低至髋部附近或更低，分处躯干两侧',arms,(y.min(1)>.86)&(el.min(1)>.26)&(h.prod(1)<0)&(abs(h).max(1)<.69),y.min(1),6)
    for i,t in enumerate('AB'):
        hold('arms_split_'+t,'arms',t+'腕高过肩线，另一腕明显低于肩线',[4,7],(y[:,i]<-.49)&(y[:,1-i]>.59),y[:,1-i]-y[:,i])
    for a,b,sg in crossings(sep,core&valid[:,[4,7]].all(1),.64,1.40):
        flags=[]
        if np.min((abs(h[b])-abs(h[a]))*sg)<.17 or h[a:b+1].prod(1).max()>0:flags.append('asymmetric_or_cross')
        add('wrists_open' if sg>0 else 'wrists_close','arms',a,b,'双腕横向间距'+('拉开' if sg>0 else '缩小'),[4,7],sep,flags)
    feet=[9,10,12,13]
    good=core&valid[:,feet].all(1)
    gap=abs(z[:,10,0]-z[:,13,0]);height=abs(z[:,10,1]-z[:,13,1])
    hold('wide','legs','双踝横向分开，间距超过约一个躯干长度',feet,(gap>=1.10)&(height<.24)&(z[:,10,0]*z[:,13,0]<0),gap,6)
    for a,b,sg in crossings(gap,good,.50,.96,16):
        flags=[];sl=slice(a,b+1)
        if height[sl].max()>.38:flags.append('depth_or_lift')
        if (z[sl,10,0]-z[sl,13,0]).min()<=0<=(z[sl,10,0]-z[sl,13,0]).max():flags.append('ankle_cross')
        if any(not valid[[a,b]][:,js].any(1).all()for js in ([18,19,20],[21,22,23])):flags.append('foot_unclear')
        if abs(gap[b]-gap[a])<.65*np.abs(np.diff(gap[sl])).sum():flags.append('reversal')
        add('ankle_gap_increases'if sg>0 else 'ankle_gap_decreases','legs',a,b,'双踝横向间距'+('拉开'if sg>0 else '缩小'),feet,gap,flags)
    for t,j,k in [('A',10,13),('B',13,10)]:
        dh=z[:,k,1]-z[:,j,1];dk=z[:,k-1,1]-z[:,j-1,1]
        hold('knee_high','leg_'+t,t+'膝接近髋高或更高，脚踝高于另一侧',feet,(z[:,j-1,1]<1.02)&(dk>.38)&(dh>.44),dh,4)
        for a,b,sg in crossings(dh,good,.13,.48,14):
            flags=[];hi,lo=(b,a) if sg>0 else (a,b);u=L[a:b+1].mean()
            if dh[lo]<-.23 or dk[hi]<.24 or dk[hi]-dk[lo]<.16:flags.append('knee_uncertain')
            if (x[lo,j,1]-x[hi,j,1])<.29*u or (x[lo,j-1,1]-x[hi,j-1,1])<.16*u or abs(x[lo,k,1]-x[hi,k,1])>.22*u:flags.append('relative_only')
            if np.min(np.linalg.norm(z[a:b+1,10]-z[a:b+1,13],axis=1))<.16:flags.append('ankle_overlap')
            add('leg_lift'if sg>0 else 'leg_lower','leg_'+t,a,b,t+'侧膝与踝一起'+('上抬'if sg>0 else '下落'),feet,dh,flags)
    # Short rhythmic excursions: compare hips to ankles, so camera translation cancels.
    # Peaks are geometric extrema, not beats, landing times or claims of weight transfer.
    ext=((x[:,10,1]+x[:,13,1])/2-hip[:,1])
    filt=np.convolve(ext,[.25,.5,.25],mode='same')
    filt[0]=ext[0];filt[-1]=ext[-1]
    turning=np.flatnonzero(np.diff(np.sign(np.diff(filt))))+1
    for a,b in zip(turning,turning[1:]):
        a=int(a);b=int(b)
        if not 3<=b-a<=14:continue
        sl=slice(a,b+1)
        if not good[max(0,a-1):min(81,b+2)].all():continue
        u=L[a:b+1].mean();d=filt[b]-filt[a]
        if abs(d)<.135*u:continue
        sign=np.sign(d);flags=[]
        if sign*(hip[a,1]-hip[b,1])<.10*u or sign*(ctr[a,1]-ctr[b,1])<.08*u:flags.append('relative_only')
        if max(np.ptp(x[sl,10,1]),np.ptp(x[sl,13,1]))>.13*u or np.ptp(L[sl])>.14*u:flags.append('feet_or_scale')
        if height[sl].max()>.28:flags.append('depth_or_lift')
        add('hip_rise' if d>0 else 'hip_drop','torso',a,b,'髋部相对双踝'+('上升'if d>0 else '下沉'),feet,ext,flags,'pixel_y_gap')
    return sorted(features,key=lambda f:(f['first'],f['last'],f['track'],f['kind']))
