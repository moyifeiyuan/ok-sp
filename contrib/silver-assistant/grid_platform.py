"""Short, map-bound approach after a grid shield is visually confirmed absent."""
from functools import lru_cache
from io import BytesIO
import hashlib,math
import cv2
import numpy as np
import atlas_store as st
import grid_lane as lane
import grid_carry as gc
import grid_scout as scout
from growth import ensure

FILE='grid-landing-v1.npz'
DIGEST='d05a5eb769df9e191dffb565cb5f1603a03c28fa4cd9c46627fd748441472afe'


@lru_cache(maxsize=1)
def _read(raw,rev,digest):
    if hashlib.sha256(raw).hexdigest()!=digest:return
    with np.load(BytesIO(raw),allow_pickle=False) as db:
        if str(db['rev'])!=rev:return
        return int(db['instance']),db['h']


def chart(data,box):
    area=gc.chart(data)
    if not area or box.z is None:return
    path=st.BASE/FILE
    try:
        if path.resolve()!=path or not path.is_file() or path.stat().st_size>32768:return
        with path.open('rb') as stream:result=_read(stream.read(32769),st.REV,DIGEST)
    except (OSError,RuntimeError,ValueError):return
    if not result:return
    instance,h=result
    if instance!=area.instance or h.shape!=area.h.shape or h.dtype!=np.int16:return
    p=lane.cell(area,box.x,box.y)
    if not lane.inside(area,p) or h[p]!=5766 or abs(box.z-32317.66)>1:return
    from copy import copy
    a=copy(area)
    a.h=h
    a.feet=h>=0
    return a


def lip(z,t):
    # Only the actual metal platform and its exact adjacent stone floor.
    return (z==2142 and t==5766) or (z==5766 and t==2142)


class Approach:
    edge=staticmethod(lip)

    def __init__(self,data,box,blocks):
        self.a=a=chart(data,box)
        ensure(a is not None,'缺少同版宝箱平台地形')
        self.box=box
        self.valid=a.feet&~a.spot((box.x,box.y),2.03)&~a.spot(data['points']['seated'],3.05)
        for obstacle in blocks:
            self.valid&=~a.spot((obstacle['x'],obstacle['y']),obstacle.get('radius',11)+a.pitch)
        self.width=cv2.distanceTransform(self.valid.astype(np.uint8),cv2.DIST_L2,5)
        self.safe=self.width>1.4
        self.goal=(a.h==5766)&a.spot((box.x,box.y),3.95)&self.safe

    def route(self,f):
        a=self.a
        p=lane.cell(a,f.x,f.y)
        ensure(lane.inside(a,p) and self.valid[p],'不在可确认的箱前地面')
        start=np.zeros_like(self.valid)
        start[p]=True
        dx,dy=lane.direction(f.angle)
        forward=(self.box.x-a.x)*dx+(self.box.y-a.y)*dy
        goals=self.goal&(forward>=1.)
        path=gc.connect(a.h,self.safe|start,start,goals,a.flora,limit=2100,step_ok=self.edge)
        ensure(path and len(path)<=46,'箱前通路受阻或朝向不合适')
        return [(float(a.x[q]),float(a.y[q])) for q in path]

    def step(self,f,path):
        a=self.a
        here=f.x,f.y
        if len(path)==1:return
        best=None
        aim=path[min(len(path)-1,5)]
        for n,key in enumerate(scout.KEYS):
            ux,uy=lane.direction(f.angle+45*n)
            for sec in (.04,.055,.075,.10,.125,.15):
                def at(speed):return f.x+ux*speed*sec,f.y+uy*speed*sec
                q,far=at(16),at(21)
                gain=math.dist(aim,here)-math.dist(aim,q)
                end=lane.cell(a,*far)
                if not lane.inside(a,end) or not self.safe[end]:continue
                if gain<.09:
                    if len(path)>3 or not self.goal[lane.cell(a,*q)] or not self.goal[end]:continue
                    gain=.12
                if not lane.clear(a,self.valid,*here,*far,step_ok=self.edge):continue
                if not all(lane.clear(a,self.valid,f.x-t*uy,f.y+t*ux,far[0]-t*uy,far[1]+t*ux,
                                      step_ok=self.edge) for t in (-.28,.28)):continue
                drift=max(min(math.dist(h,p) for p in path[:10]) for h in (at(10),q,far))
                if drift>1.3:continue
                score=gain-.52*drift-.38*math.dist(far,aim)
                if best is None or score>best[0]:best=score,key,sec
        if best:return best[1:]


def preview(data,box,blocks):
    delivery=lane.preview(data,blocks)
    if not delivery or 'end' not in delivery:return
    from atlas_cv import Fix
    f=Fix(*delivery['end'],delivery['angle'],1.36,20,.25)
    app=Approach(data,box,blocks)
    path=app.route(f)
    return dict(nodes=len(path),start=delivery['end'],end=[round(v,4) for v in path[-1]],
                uncertain=sum(int(app.a.flora[lane.cell(app.a,*p)]) for p in path),
                step_height=36.24,inputs=0,verified=False)
