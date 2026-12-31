"""Feedback controller for a fixed-view electric core. Coordinates are map pixels."""
import math
import cv2
import numpy as np
import grid_carry as gc
import grid_scout as scout
from growth import ensure
from client import Stop


def direction(angle):
    t=math.radians(angle)
    return math.sin(t),-math.cos(t)


def delta(a,b):
    return abs((a-b+180)%360-180)


def cell(a,x,y):
    return round((x-a.origin[0])/a.pitch)+a.c,round((y-a.origin[1])/a.pitch)+a.c


def inside(a,p):
    return 0<=p[0]<a.h.shape[0] and 0<=p[1]<a.h.shape[1]


def clear(a,valid,x,y,u,v,*,step_ok=None):
    # Cover the entire swept segment, including both sides of diagonal crossings.
    i,j=cell(a,x,y)
    if not inside(a,(i,j)) or not valid[i,j]:return False
    n=max(1,math.ceil(math.hypot(u-x,v-y)*3/a.pitch))
    for k in range(1,n+1):
        r,s=cell(a,x+(u-x)*k/n,y+(v-y)*k/n)
        if not inside(a,(r,s)) or not valid[r,s]:return False
        if (r,s)==(i,j):continue
        z,t=int(a.h[i,j]),int(a.h[r,s])
        if not gc.traversable(z,t,step_ok):return False
        if i!=r and j!=s:
            for p in ((i,s),(r,j)):
                if not valid[p] or not all(gc.traversable(s,int(a.h[p]),step_ok) for s in (z,t)):return False
        i,j=r,s
    return True


class Lane:
    def __init__(self,data,blocked,angle,span=15):
        a=self.a=gc.chart(data)
        ensure(a is not None and a.instance==data['instance'],'无匹配的搬运地形')
        self.angle=angle
        self.data=data
        self.offset=dx,dy=tuple(round(span*t) for t in direction(angle))
        # A nominal 300 world units, expanded one cell along both axes.
        self.valid=np.ones_like(a.feet)
        self.risk=np.zeros_like(a.feet)
        for i in range(dx-1,dx+2):
            for j in range(dy-1,dy+2):
                v,r=a.corridor(i,j,blocked)
                self.valid&=v
                self.risk|=r
        self.width=cv2.distanceTransform(self.valid.astype(np.uint8),cv2.DIST_L2,5)
        self.safe=self.width>1.01
        seat=data['points']['seated']
        self.goal=seat[0]-dx*a.pitch,seat[1]-dy*a.pitch
        self.targets=a.spot(self.goal,1.48)&self.safe
        self.path=[]
        self.cursor=0

    def start(self):
        a=self.a
        core=self.data['points']['core']
        dx,dy=self.offset
        pose=self.data['scout'][-1]
        match=gc.shift(a.spot(core,1.4),dx,dy)&a.spot(pose,1.63)
        ang=np.degrees(np.arctan2(core[0]-a.x,a.y-core[1]))
        return match&(np.abs((ang-self.angle+180)%360-180)<=11)&self.safe

    def route(self,start=None):
        a=self.a
        starts=self.start()
        if start is not None:
            p=cell(a,*start)
            ensure(inside(a,p) and self.valid[p],'当前握持位置有碰撞风险')
            starts=np.zeros_like(self.valid)
            starts[p]=True
        valid=self.safe.copy()
        if start is not None:valid[p]=True
        result=gc.connect(a.h,valid,starts,self.targets,self.risk)
        ensure(result,'站位、核心或连接线没有连续安全通路')
        self.path=[(float(a.x[p]),float(a.y[p])) for p in result]
        self.cursor=0
        self.risks=sum(int(self.risk[p]) for p in result)
        return self

    def preview(self):
        return dict(pickup=[round(x,4) for x in self.path[0]],end=[round(x,4) for x in self.path[-1]],
                    angle=self.angle,offset=self.offset,
                    nodes=len(self.path),uncertain=self.risks,verified=False,inputs=0,
                    envelope_cells=9,mode='固定握持距离假设，实测偏移未知')

    def step(self,f,speed=6.,only=None):
        ensure(delta(f.angle,self.angle)<2.75,'持物视角偏离，不能沿用旧路线')
        a=self.a
        p=cell(a,f.x,f.y)
        ensure(inside(a,p) and self.valid[p],'偏离可搬运区域')
        here=f.x,f.y
        line=self.path
        i=min(range(max(0,self.cursor-4),min(len(line),self.cursor+18)),key=lambda j:math.dist(line[j],here))
        ensure(math.dist(line[i],here)<=2.55,'偏离搬运路线')
        self.cursor=i
        if math.dist(here,self.goal)<=1.55 and i>=len(line)-5:return
        target=line[min(i+7,len(line)-1)]
        best=None
        for n,key in enumerate(scout.KEYS):
            x,y=direction(f.angle+n*45)
            def at(d):return f.x+d*x,f.y+d*y
            for sec in (.045,.055,.065,.085,.11,.17,.25,.36,.48,.59):
                if only and (key,sec)!=only:continue
                length=sec*speed
                lo,hi=at(sec*3.7),at(sec*8.4+.16)
                q=at(length)
                benefit=math.dist(target,here)-math.dist(target,q)
                if benefit<(.02 if only else .10):continue
                far=cell(a,*hi)
                if not inside(a,far) or not self.safe[far]:continue
                if not self.safe[cell(a,*q)]:continue
                if not clear(a,self.valid,*here,*hi):continue
                if not all(clear(a,self.valid,f.x-t*y,f.y+t*x,hi[0]-t*y,hi[1]+t*x)
                           for t in (-.24,.24)):continue
                window=line[max(0,i-2):i+13]
                drift=max(min(math.dist(v,w) for w in window) for v in (lo,q,hi))
                if drift>1.7:continue
                score=benefit-.62*drift-.36*math.dist(target,hi)-.55/max(1,float(self.width[cell(a,*q)]))
                if best is None or score>best[0]:best=score,key,sec
        ensure(best,'没有足够余量进行持物短步')
        return best[1:]


def preview(data,blocked):
    if not data.get('scout') or not gc.chart(data):return
    s=data['scout'][-1]
    x,y=data['points']['core'][:2]
    angle=round(math.degrees(math.atan2(x-s[0],s[1]-y)),1)
    try:return Lane(data,blocked,angle).route().preview()
    except Stop as exc:return dict(verified=False,inputs=0,blocked_reason=str(exc))
