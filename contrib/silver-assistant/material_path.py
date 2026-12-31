"""Infer a temporary wall from three nearby, aligned collisions in the current area."""
import math
from functools import lru_cache

import cv2
import numpy as np
import chest_routes as routes


def links(f,m,blocks):
    rows=[p for p in blocks if p.get('kind')!='fight' and p.get('radius',11)>=8
          and routes.distance_to_line(p,f,m)<90]
    chain=[]
    def xy(p):return p['x'],p['y']
    for b in rows:
        for i,a in enumerate(rows):
            u,v=a['x']-b['x'],a['y']-b['y']
            l=math.hypot(u,v)
            if not 14<=l<=38:continue
            for c in rows[i+1:]:
                x,y=c['x']-b['x'],c['y']-b['y']
                r=math.hypot(x,y)
                if not 14<=r<=38 or l+r<42 or u*x+v*y>-.94*l*r:continue
                if any(math.dist(xy(p),routes.xy(m))<19 for p in (a,b,c)):continue
                for p in (a,c):
                    for t in (.25,.5,.75):
                        h=round(b['x']*(1-t)+p['x']*t,2),round(b['y']*(1-t)+p['y']*t,2)
                        if math.dist(h,routes.xy(f))<12 or math.dist(h,routes.xy(m))<18:continue
                        if all(math.dist(h,q)>4 for q in chain):chain.append(h)
                if len(chain)>=40:break
            if len(chain)>=40:break
        if len(chain)>=40:break
    return [dict(x=x,y=y,radius=11,kind='inferred') for x,y in chain]


@lru_cache(maxsize=1)
def street_weights():
    # Put a soft margin around large copper-coloured roof sections. It
    # must remain possible to follow real streets under an overhang.
    base=routes.cost_grid()
    image=cv2.imdecode(np.fromfile(routes.BASE/'assets/map.png',np.uint8),1)
    if image is None or image.shape!=(4096,6144,3):raise routes.Stop("地面底图异常")
    b,g,r=cv2.split(cv2.resize(image,base.shape[::-1],interpolation=cv2.INTER_AREA).astype(np.float32))
    roof=((r-g>24)&(r>96)&(r-b>38)).astype(np.uint8)
    kernel=np.ones((3,3),np.uint8)
    groups=cv2.morphologyEx(roof,cv2.MORPH_CLOSE,kernel)
    return base+8*cv2.dilate(groups,kernel)


def narrow_exit(f,goal,blocks,weights):
    # An 8 px cell can cover both edges of an alley. Refine just the
    # approach to a nearby street and validate each final segment in world units.
    if not 24<=f.distance(goal)<=185:return []
    scale=2
    w,h=weights.shape[1]*routes.STEP,weights.shape[0]*routes.STEP
    def cell(p):return int(p.x//scale),int(p.y//scale)
    (sx,sy),(ex,ey)=cell(f),cell(goal)
    x0=max(0,min(sx,ex)-16)
    y0=max(0,min(sy,ey)-16)
    x1=min(w//scale,max(sx,ex)+17)
    y1=min(h//scale,max(sy,ey)+17)
    if not all(x0<=x<x1 and y0<=y<y1 for x,y in ((sx,sy),(ex,ey))):return []
    y,x=np.mgrid[y0:y1,x0:x1]*scale+scale//2
    cost=weights[y//routes.STEP,x//routes.STEP].astype(np.float64)
    # The nearest road runs straight away from the alley. Leaving its
    # axis to skirt the colour of a bridge can route into the adjacent facade.
    if abs(f.x-goal.x)<1:cost+=np.abs(x-f.x)*.4
    elif abs(f.y-goal.y)<1:cost+=np.abs(y-f.y)*.4
    for p in blocks:
        gap=np.hypot(x-p['x'],y-p['y'])-p.get('radius',11)
        cost+=np.maximum(0.,6-gap)
        cost[gap<.4]=np.inf
    cost[sy-y0,sx-x0]=1
    path=routes.trace(cost,(sx-x0,sy-y0),(ex-x0,ey-y0))
    if not path:return []
    points=[f]+[routes.node(float(x[j,i]),float(y[j,i])) for i,j in path[1:-1]]+[goal]
    result=[]
    i=0
    while i<len(points)-1:
        for k in range(min(i+13,len(points)-1),i,-1):
            a,b=points[i],points[k]
            if routes.obstructed(a,[b],blocks):continue
            if k>i+1 and routes.segment_cost(a,b,weights)>1.15*sum(
                    routes.segment_cost(u,v,weights) for u,v in zip(points[i:k],points[i+1:k+1])):continue
            result.append(b)
            i=k
            break
        else:return []
    return result if routes.length(f,result)<1.7*f.distance(goal)+24 else []


def avenue(f,m,blocks,weights):
    # Search along the longer axis for a nearby, continuous low-cost strip.
    # Join both ends by A*, never shortcut diagonally through the inferred wall.
    horizontal=abs(f.x-m.x)>=abs(f.y-m.y)
    def project(p):return routes.xy(p) if horizontal else (p.y,p.x)
    def point(u,v):return routes.node(u,v) if horizontal else routes.node(v,u)
    a,b=project(f)
    x,y=project(m)
    span=abs(x-a)
    if span<125 or abs(y-b)>span*.6:return []
    field=weights if horizontal else weights.T
    step=routes.STEP
    i,j=sorted((int(a//step),int(x//step)))
    if i<0 or j>=field.shape[1]:return []
    choices=[]
    for k in range(max(1,int(min(b,y)//step)-19),min(field.shape[0]-1,int(max(b,y)//step)+20)):
        cross=(k+.5)*step
        legs=abs(b-cross)+abs(y-cross)
        if legs>315 or legs+span>580:continue
        strip=field[k,i:j+1]
        if (strip.max()>4 or strip.mean()>1.94 or
                field[k-1:k+2,i:j+1].mean()>2.45):continue
        start,end=point(a,cross),point(x,cross)
        if routes.obstructed(start,[end],blocks):continue
        choices.append((legs+span*float(strip.mean()),k))
    for _,k in sorted(choices)[:3]:
        v=(k+.5)*step
        start,end=point(a,v),point(x,v)
        access=routes.grid_route(f,start,blocks,weights) or narrow_exit(f,start,blocks,weights)
        finish=routes.grid_route(end,m,blocks,weights)
        if not access or not finish:continue
        count=math.ceil(span/40)
        middle=[point(a+(x-a)*n/count,v) for n in range(1,count+1)]
        line=access+middle+finish
        if acceptable(f,m,line,blocks):return line
    return []


def acceptable(f,m,line,blocks):
    return (bool(line) and line[-1]==m and not routes.obstructed(f,line,blocks)
            and routes.length(f,line)<=min(600,3*f.distance(m)+80)
            and all(a.distance(b)<=55 for a,b in zip([f]+line,line)))


def plan(f,m):
    if f.distance(m)<28:return []
    active=routes.failed()
    virtual=links(f,m,active)
    blocks=active+virtual
    near=sum(p.get('kind')!='fight' and p.get('radius',11)>=8 and
             routes.distance_to_line(p,f,m)<35 for p in active)
    if near>=2 and f.distance(m)>=125:
        line=avenue(f,m,blocks,street_weights())
        if line:return line
    if not virtual:return []
    line=routes.grid_route(f,m,blocks,street_weights())
    return line if acceptable(f,m,line,blocks) else []
