"""Observe a stopped street scene. Optical motion is only a reason to wait."""
import math
import cv2
import numpy as np
from client import Stop
from growth import ensure
from vision import exploring

LIMIT=6
EXTENDED=14
DELAY=.28
H,W=270,480
Y,X=np.indices((H,W))
MASK=((X>=68)&(X<=411)&(Y>=46)&(Y<=218)&
      ~((X>=130)&(X<=220)&(Y>=77))&~((X>220)&(X<=278)&(Y>=180))).astype(np.uint8)*255


def crop(image):
    ensure(isinstance(image,np.ndarray) and image.dtype==np.uint8 and image.shape==(1080,1920,3),
           '街道观察画面尺寸异常')
    return cv2.cvtColor(cv2.resize(image,(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)


def motion(a,b):
    """Classify consistent local flow relative to the surrounding street."""
    result=dict(state='uncertain',tracks=0,cluster=0)
    if np.array_equal(a,b):return dict(result,state='frozen')
    pts=cv2.goodFeaturesToTrack(a,650,.006,5,mask=MASK,blockSize=5)
    if pts is None or len(pts)<32:return result
    opts=dict(winSize=(15,15),maxLevel=2,criteria=(3,16,.02))
    nxt,ok,error=cv2.calcOpticalFlowPyrLK(a,b,pts,None,**opts)
    rev,back,_=cv2.calcOpticalFlowPyrLK(b,a,nxt,None,**opts)
    valid=(ok[:,0]>0)&(back[:,0]>0)&(error[:,0]<18)&(np.linalg.norm((rev-pts)[:,0],axis=1)<.85)
    p,q=pts[valid,0],nxt[valid,0]
    result['tracks']=int(len(p))
    if len(p)<32:return result
    model,inliers=cv2.estimateAffinePartial2D(p,q,ransacReprojThreshold=1.05,maxIters=150)
    if model is None:return result
    stable=inliers.ravel().astype(bool)
    if stable.sum()<max(25,.58*len(p)) or cv2.contourArea(cv2.convexHull(p[stable]))<12500:return result
    corners=np.array([[70,50],[410,50],[410,215],[70,215]])
    shift=float(np.max(np.linalg.norm(corners@model[:,:2].T+model[:,2]-corners,axis=1)))
    result['camera_px']=round(shift,2)
    if shift>3.:return dict(result,state='camera')
    delta=q-(p@model[:,:2].T+model[:,2])
    length=np.linalg.norm(delta,axis=1)
    # Ignore tree crowns, the near shoulder and small upper-body gestures.
    # This is a cue for visible lateral traffic only, never a depth estimate.
    moving=((length>=2.3)&(length<=38)&(np.abs(delta[:,0])>=1.9)
            &(p[:,0]>101)&(p[:,0]<354)&(p[:,1]>109)&(p[:,1]<206)
            &~((q[:,0]>130)&(q[:,0]<=220)&(q[:,1]>77))
            &~((q[:,0]>220)&(q[:,0]<279)&(q[:,1]>=180)))
    pos=p[moving]
    if len(pos)>=5:
        unit=delta[moving]/length[moving,None]
        for xy,v in zip(pos,unit):
            keep=(np.sum((pos-xy)**2,axis=1)<34**2)&((unit@v)>.76)
            if keep.sum()<5 or np.ptp(pos[keep,1])<14 or np.count_nonzero(pos[keep,1]>=155)<3:continue
            result['cluster']=max(result['cluster'],int(keep.sum()))
    return dict(result,state='moving' if result['cluster']>=5 else 'quiet')


def burst(images):
    a,m,b=images
    broad=motion(a,b)
    if broad['state'] in ('moving','camera'):return broad
    # Fast crossings can move beyond the search radius over the full pause.
    pair=[motion(a,m),motion(m,b)]
    for status in ('camera','moving'):
        for row in pair:
            if row['state']==status:return row
    if broad['state']=='quiet' and not any(r['state']=='quiet' for r in pair):
        return dict(broad,state='uncertain')
    return broad


def sample(c):
    images=[]
    for i in range(3):
        if i:c.sleep(DELAY/2)
        image=c.grab()
        ensure(exploring(image),'等待通行时离开探索界面')
        images.append(crop(image))
    return burst(images)


def probe(cancel):
    from bg_capture import Reader
    from grid_grip import fix
    with Reader(cancel,lambda *args:None,timeout=25) as c:
        f=fix(c.grab())
        rows=[sample(c) for _ in range(4)]
        g=fix(c.grab())
        c.check()
        return dict(task='StreetProbe',samples=rows,inputs=0,verified=False,
                    stationary=f.distance(g)<.75 and abs((g.angle-f.angle+180)%360-180)<2.,
                    scope='只读画面运动，无法判断物体类别、距离或通行权限。')


def validate(d):
    if 'traffic_wait' not in d:return
    w=d['traffic_wait']
    ensure(type(w) is dict and d.get('phase')=='walk' and d.get('stalls') in (1,2)
           and d.get('seconds')==0 and w.get('step')==d.get('steps') and type(w.get('step')) is int
           and type(w.get('seen')) is bool and type(w.get('rounds')) is int
           and type(w.get('extended',False)) is bool
           and ((w['seen'] and LIMIT<=w['rounds']<EXTENDED) if w.get('extended') else 0<=w['rounds']<LIMIT)
           and type(w.get('at')) is list and len(w['at'])==2
           and all(type(v) in (float,int) and abs(v)<10000 for v in w['at'])
           and math.dist(w['at'],d['last'])<.75 and type(w.get('angle')) in (float,int)
           and -180<=w['angle']<=180 and d.get('yaw',{}).get('phase')!='turn','等待通行的断点异常')


def stationary(w,f):
    ensure(math.dist(w['at'],(f.x,f.y))<.75 and abs((w['angle']-f.angle+180)%360-180)<2.,
           '等待期间位置或朝向变化，暂停原路线')


def wait(c,d,f,persist,locate,guard,prefer_wait=None):
    # This routine has no movement or interaction primitives. Occupancy is
    # suspected only after a measured stall. Never add a permanent wall.
    w=d.setdefault('traffic_wait',dict(at=[f.x,f.y],angle=f.angle,rounds=0,step=d['steps'],seen=False))
    validate(d)
    stationary(w,f)
    quiet=0
    d['brake_steps']=3
    persist()
    while True:
        guard()
        result=sample(c)
        g=locate(f)
        stationary(w,g)
        guard()
        f=g
        state=result['state']
        if state=='moving':w['seen']=True
        quiet=quiet+1 if state=='quiet' else 0
        if quiet>=(2 if w['seen'] else 1):
            d.pop('traffic_wait')
            d['last']=[f.x,f.y]
            persist()
            return f
        w['rounds']+=1
        if w['rounds']==LIMIT and w['seen']:
            # A crossing needs two clean windows, even at the time limit.
            if quiet or (state=='moving' and prefer_wait and prefer_wait(f)):
                w['extended']=True
                persist()
                c.log('复查通行情况，暂不改道')
                continue
        if w['rounds']==(EXTENDED if w.get('extended') else LIMIT):
            if state=='moving':
                # Keep a resumable observation until a replacement is proven.
                # A stop between planning and saving must not lose this route.
                w.pop('extended',None)
                w['rounds']=0
                persist()
                c.log('停步后仍有横向运动，尝试本次绕行')
                return f
            # A later invocation may reassess the view, never reuse a quiet
            # sample from an earlier session.
            w.pop('extended',None)
            w['rounds']=0
            persist()
            raise Stop('尚未取得稳定的街道画面，保留观察点')
        persist()
        if w['rounds']==1:c.log('暂时停步，复查街道画面')
