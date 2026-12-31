"""Local, bounded planning for a character and a carried electric core.
Geometry is advisory. The measured camera-to-payload offset is not yet available.
"""
from functools import lru_cache
import hashlib,heapq,math
from io import BytesIO
import numpy as np
import cv2
import atlas_store as st

FILE='grid-carry-v1.npz'
DIGEST='ff3dad3963d6fb39c01448f481a612c99b471ce248daefc76a71a19fe879f530'


@lru_cache(maxsize=1)
def _read(path,key,rev,digest):
    if path.resolve()!=path or not path.is_file() or not 0<key[0]<32768:return
    with path.open('rb') as stream:raw=stream.read(32769)
    if hashlib.sha256(raw).hexdigest()!=digest:return
    with np.load(BytesIO(raw),allow_pickle=False) as data:
        if str(data['rev'])!=rev:return
        return Chart(**{k:data[k] for k in data.files if k!='rev'})


def chart(layout):
    if not layout:return
    try:
        path=st.BASE/FILE
        s=path.stat()
        area=_read(path,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),st.REV,DIGEST)
        if area and area.instance==layout['instance']:return area
    except (OSError,RuntimeError,ValueError,KeyError):return


def shift(mask,dx,dy):
    # Return a player mask for an offset point. Never wrap off-grid pixels.
    n,m=mask.shape
    result=np.zeros_like(mask)
    if abs(dx)<n and abs(dy)<m:
        result[max(0,-dx):min(n,n-dx),max(0,-dy):min(m,m-dy)]=mask[max(0,dx):min(n,n+dx),max(0,dy):min(m,m+dy)]
    return result


def traversable(z,t,step_ok):
    return abs(z-t)<=1800 or (step_ok is not None and step_ok(z,t))


def connect(height,allowed,starts,goals,risk,limit=24000,*,step_ok=None):
    starts=starts&allowed
    goals=goals&allowed
    if not starts.any() or not goals.any():return []
    n,m=allowed.shape
    target=np.argwhere(goals).mean(0)
    ox,oy=map(float,target)
    radius=max(math.hypot(x-ox,y-oy) for x,y in np.argwhere(goals))
    def estimate(x,y):return max(0.,math.hypot(x-ox,y-oy)-radius)
    best={}
    previous={}
    todo=[]
    for i,j in np.argwhere(starts):
        p=int(i),int(j)
        best[p]=2. if risk[p] else 0.
        heapq.heappush(todo,(best[p]+estimate(*p),best[p],p))
    width=cv2.distanceTransform(allowed.astype(np.uint8),cv2.DIST_L2,3)
    while todo and limit>0:
        _,cost,p=heapq.heappop(todo)
        if cost!=best[p]:continue
        if goals[p]:
            path=[p]
            while path[-1] in previous:path.append(previous[path[-1]])
            return path[::-1]
        limit-=1
        x,y=p
        z=int(height[p])
        for dx,dy in ((1,0),(0,1),(-1,0),(0,-1),(1,1),(1,-1),(-1,-1),(-1,1)):
            q=x+dx,y+dy
            if not (0<=q[0]<n and 0<=q[1]<m and allowed[q]):continue
            other=int(height[q])
            if not traversable(z,other,step_ok):continue
            if dx and dy and any(not allowed[v] or not all(traversable(t,int(height[v]),step_ok) for t in (z,other))
                                 for v in ((x+dx,y),(x,y+dy))):continue
            total=cost+math.hypot(dx,dy)*(1.+2./max(1.,float(width[q]))**2+2.*bool(risk[q]))
            if total>=best.get(q,math.inf):continue
            best[q]=total
            previous[q]=p
            heapq.heappush(todo,(total+estimate(*q),total,q))
    return []


class Chart:
    def __init__(self,walkable,ray,free,flora,origin,center,instance,pitch):
        self.h=walkable
        self.feet=walkable>=0
        self.free=free
        self.ray=ray
        self.flora=flora>0
        self.origin=tuple(map(float,origin))
        self.c=int(center)
        self.instance=int(instance)
        self.pitch=float(pitch)
        self.x,self.y=np.indices(self.h.shape)
        self.x=self.origin[0]+(self.x-self.c)*self.pitch
        self.y=self.origin[1]+(self.y-self.c)*self.pitch

    def corridor(self,dx,dy,blocked):
        core=self.free.copy()
        feet=self.feet.copy()
        ray=self.ray.copy()
        for q in blocked:
            blocked_xy=(self.x-q['x'])**2+(self.y-q['y'])**2<=(q.get('radius',11)+self.pitch)**2
            feet&=~blocked_xy
            core&=~blocked_xy
            ray&=~blocked_xy
        valid=feet&shift(core,dx,dy)
        risk=self.flora|shift(self.flora,dx,dy)
        n=max(abs(dx),abs(dy))*2
        for i in range(1,n):
            a,b=round(i*dx/n),round(i*dy/n)
            valid&=shift(ray,a,b)
            risk|=shift(self.flora,a,b)
        return valid,risk

    def spot(self,target,radius):
        return np.hypot(self.x-target[0],self.y-target[1])<=radius

    def solve(self,points,blocked,offsets):
        pickup=self.spot(points['core'],1.05)
        end=self.spot(points['seated'],.86)
        best=None
        count=0
        for dx,dy in offsets:
            if not 8<=math.hypot(dx,dy)<=19:continue
            start=shift(pickup,dx,dy)
            stop=shift(end,dx,dy)
            valid,risk=self.corridor(dx,dy,blocked)
            if not (start&valid).any() or not (stop&valid).any():continue
            # The two object locations must be connected on this same heading.
            _,labels=cv2.connectedComponents(valid.astype(np.uint8),connectivity=4)
            if not set(labels[start&valid]).intersection(labels[stop&valid]):continue
            count+=1
            path=connect(self.h,valid,start,stop,risk)
            if not path:continue
            uncertain=sum(int(risk[p]) for p in path)
            score=len(path)+2*uncertain
            if best is None or score<best[0]:best=score,path,dx,dy,risk
            if count>=6:break
        if not best:return
        _,path,dx,dy,risk=best
        def sample(p):
            x,y,z=float(self.x[p]),float(self.y[p]),32260+int(self.h[p])/100
            return [round(x,4),round(y,4),round(z,2),round(x+dx*self.pitch,4),round(y+dy*self.pitch,4),round(z+118,2)]
        return dict(profile=[dx,dy],yaw=round(math.degrees(math.atan2(dx,-dy)),2),
                    span=round(math.hypot(dx,dy)*20,2),path=[sample(p) for p in path],
                    uncertain_steps=[i for i,p in enumerate(path) if risk[p]],
                    verified=False,inputs=0)


def plans(layout,blocks):
    area=chart(layout)
    if not area:return
    offsets=[]
    for degrees in range(-180,180,15):
        a=math.radians(degrees)
        for d in (12,15,9,18):
            offset=round(d*math.sin(a)),round(-d*math.cos(a))
            if offset not in offsets:offsets.append(offset)
    return area.solve(layout['points'],blocks,offsets)
