"""Short-range minimap odometry. Never replaces an absolute fix or issues input."""
import math
import cv2
import numpy as np
from atlas_cv import Fix
from client import Stop

CENTER=np.array([92.,92.5])
Y,X=np.indices((185,185))
R=np.hypot(X-CENTER[0],Y-CENTER[1])
MASK=((R>24)&(R<69)).astype(np.uint8)*255


def gray(crop):
    if not isinstance(crop,np.ndarray) or crop.shape!=(185,185,3) or crop.dtype!=np.uint8:
        raise Stop('小地图采样尺寸无效')
    return cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)


class Anchor:
    """Fit the current minimap directly to one reference, without integrating drift."""
    def __init__(self,crop,fix):
        if not (fix.count>=16 and 0<=fix.error<.8 and 1.30<fix.scale<1.44
                and 0<fix.x<6144 and 0<fix.y<4096 and -180<=fix.angle<=180):
            raise Stop('运动参考点不稳定')
        self.base=fix
        self.image=gray(crop)
        self.p=cv2.goodFeaturesToTrack(self.image,100,.006,7,mask=MASK,blockSize=5)
        if self.p is None or len(self.p)<24:raise Stop('运动参考地标不足')
        t=math.radians(fix.angle)
        self.to_map=fix.scale*np.array([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]])

    def locate(self,crop):
        g=gray(crop)
        opt=dict(winSize=(13,13),maxLevel=1,criteria=(3,14,.015))
        p=self.p
        q,ok,e=cv2.calcOpticalFlowPyrLK(self.image,g,p,None,**opt)
        r,back,_=cv2.calcOpticalFlowPyrLK(g,self.image,q,None,**opt)
        radius=np.linalg.norm(q[:,0]-CENTER,axis=1)
        good=(ok[:,0]>0)&(back[:,0]>0)&(e[:,0]<12)&(np.linalg.norm((p-r)[:,0],axis=1)<.5)&(radius>21)&(radius<72)
        p=p[good,0];q=q[good,0]
        if len(p)<18:raise Stop('运动跟踪地标流失')
        # Pixels in the new frame map back to the original minimap.
        m,mask=cv2.estimateAffinePartial2D(q,p,ransacReprojThreshold=.65,maxIters=200)
        if m is None:raise Stop('运动方向不明')
        keep=mask.ravel().astype(bool)
        if keep.sum()<max(16,.63*len(p),.25*len(self.p)):raise Stop('运动跟踪不一致')
        a=p[keep];b=q[keep]
        hull=cv2.convexHull(b)
        if cv2.contourArea(hull)<3200 or cv2.pointPolygonTest(hull,tuple(CENTER),True)<8:
            raise Stop('跟踪地标偏向一侧')
        scale=math.hypot(m[0,0],m[1,0])
        turn=math.degrees(math.atan2(m[1,0],m[0,0]))
        shift=m[:,:2]@CENTER+m[:,2]-CENTER
        err=float(np.median(np.linalg.norm(b@m[:,:2].T+m[:,2]-a,axis=1)))
        if abs(scale-1)>.012 or abs(turn)>9 or np.linalg.norm(shift)>15 or err>.32:
            raise Stop('小地图相对运动超出范围')
        dx,dy=self.to_map@shift
        f=self.base
        return Fix(float(f.x+dx),float(f.y+dy),(f.angle+turn+180)%360-180,f.scale*scale,
                   int(keep.sum()),err*f.scale)

def difference(a,b):return abs((a-b+180)%360-180)


def analyse(crops,stamps,start,end,*,heading=None,check=None):
    """Compare optical displacement to two independent map anchors."""
    times=np.asarray(stamps,float)
    if (times.ndim!=1 or not 6<=len(times)==len(crops)<=360
            or not np.isfinite(times).all() or np.any(np.diff(times)<=0)
            or np.max(np.diff(times))>.18 or times[-1]-times[0]>12):
        raise Stop('运动采样数量、时序或间隔不符')
    ref=Anchor(crops[0],start)
    if not (end.count>=16 and 0<=end.error<.8 and 1.30<end.scale<1.44 and -180<=end.angle<=180
            and 0<end.x<6144 and 0<end.y<4096):
        raise Stop('运动终点不稳定')
    rows=[start]
    for i,crop in enumerate(crops[1:],1):
        if check and i%8==1:check()
        f=ref.locate(crop)
        if f.distance(rows[-1])>1.3+32*(times[i]-times[i-1]):raise Stop('运动中定位跳变')
        rows.append(f)
    if rows[-1].distance(end)>.68 or difference(rows[-1].angle,end.angle)>1.2:
        raise Stop('运动与独立重定位不一致')
    xy=np.array([(f.x-start.x,f.y-start.y) for f in rows])
    span=np.linalg.norm(xy,axis=1)
    theta=math.radians(start.angle if heading is None else heading)
    u,v=math.sin(theta),-math.cos(theta)
    along=xy@np.array([u,v])
    side=xy@np.array([-v,u])
    # Reject single-frame spikes before classifying a reversal.
    med=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(along,1,mode='edge'),3),axis=1)
    run=int(np.argmax(med))
    lost=float(med[run]-np.median(med[-3:]))
    turn=max(difference(f.angle,start.angle) for f in rows)
    rebound=bool(med[run]>=1.8 and lost>=1.2 and times[-1]-times[run]>=.11 and turn<4
                 and np.sum(med[run:]+1.<med[run])>=3)
    # This measures relative map motion only. It cannot prove a landing or
    # distinguish a physical collision from manual counter-steering.
    report=dict(frames=len(times),duration_s=round(float(times[-1]-times[0]),3),
                sample_ms=round(float(np.median(np.diff(times)))*1000,2),
                peak_cm=round(float(span.max())/.0256,2),net_cm=round(float(span[-1])/.0256,2),
                forward_cm=round(float(med[run])/.0256,2),lateral_cm=round(float(abs(side).max())/.0256,2),
                return_cm=round(lost/.0256,2),reversal=rebound,max_turn_deg=round(float(turn),2),
                end_gap_cm=round(rows[-1].distance(end)/.0256,2))
    return report,rows

class Burst:
    """Only copy the game minimap in the WGC callback. Process after key release."""
    def __init__(self,size,period=.025):
        self.size=size
        self.period=period
        self.times=[]
        self.data=[]
        self.invalid=False
        w,h=size
        self.rect=math.floor(98*w/1920),math.floor(50*h/1080),math.ceil(283*w/1920),math.ceil(235*h/1080)

    def __call__(self,image,stamp):
        if self.invalid:return
        if not math.isfinite(stamp) or (self.times and stamp<=self.times[-1]):
            self.invalid=True
            return
        if self.times and stamp-self.times[-1]<self.period:return
        w,h=self.size
        if len(self.data)>=160 or image.shape!=(h,w,4) or image.dtype!=np.uint8:
            self.invalid=True
            return
        x,y,r,b=self.rect
        self.data.append(image[y:b,x:r].copy())
        self.times.append(stamp)

    def crops(self):
        if self.invalid or len(self.times)<6:raise Stop('未收到足够连续的运动画面')
        if self.size==(1920,1080):return [cv2.cvtColor(m,cv2.COLOR_BGRA2BGR) for m in self.data]
        x,y,_,_=self.rect
        w,h=self.size
        u=((X+98.5)*w/1920-.5-x).astype(np.float32)
        v=((Y+50.5)*h/1080-.5-y).astype(np.float32)
        return [cv2.remap(m,u,v,cv2.INTER_LINEAR)[:,:,:3].copy() for m in self.data]


def record(c,action):
    from bg_capture import WindowFrames
    source=getattr(c,'frames',None)
    if type(source) is not WindowFrames or not hasattr(source,'size'):
        action()
        return
    sample=Burst(source.size)
    try:source.subscribe(sample)
    except Stop:
        # Another collector owns this capture. Do not displace it.
        action()
        return
    try:action()
    finally:source.unsubscribe(sample)
    return sample


def feedback(sample,start,end,key):
    if sample is None:return
    from grid_scout import KEYS
    try:
        d,_=analyse(sample.crops(),sample.times,start,end,heading=start.angle+45*KEYS.index(key))
    except (Stop,cv2.error):return
    return d


def probe(cancel):
    from bg_capture import Reader
    from ash_flow import locator
    from vision import exploring
    import time
    with Reader(cancel,lambda *args:None,timeout=35) as c:
        loc=locator()
        if not exploring(c.grab()):raise Stop('请保持探索页面')
        sample=Burst(c.size,period=.012)
        c.frames.subscribe(sample)
        try:c.sleep(1.55)
        finally:c.frames.unsubscribe(sample)
        if not exploring(c.grab()):raise Stop('采样期间离开探索页')
        crops=sample.crops()
        if all(np.array_equal(crops[0],im) for im in crops[1:]):raise Stop('小地图没有刷新')
        first,last=loc.solve(crops[0]),loc.solve(crops[-1])
        start=time.perf_counter()
        d,_=analyse(crops,sample.times,first,last,check=c.check)
        cost=time.perf_counter()-start
        c.check()
        return dict(task='MotionProbe',inputs=0,verified=False,calibrated=False,**d,
                    tracking_ms_per_frame=round(1000*cost/(len(crops)-1),3),
                    scope='仅读取当前游戏窗口小地图的短程相对运动。无法确定高度、是否着地或可跳距离。')
