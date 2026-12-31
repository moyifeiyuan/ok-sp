"""Local street detours on measured collision meshes only, never bounding boxes."""
import hashlib,math
from io import BytesIO
from functools import lru_cache
import numpy as np
import cv2
import atlas_store as st
import grid_lane as lane
import grid_carry as gc
from growth import ensure

FILE='city-floor-v1.npz'
DIGEST='d6bafce0f02de6932f68e2fc6c0a057063a9cb3026836e32047122df375677ea'
EXTRA='activity-floor-v1.npz'
EXTRA_HASH='074cb65c7e364f73325761aed4992bb1e998189fed412b7637feed943f50ee62'
TAG=5
PITCH=.512


@lru_cache(maxsize=2)
def _read(p,key,digest,street,rev):
    if p.resolve()!=p or not 0<key[0]<=6*1024*1024:return
    with p.open('rb') as fp:raw=fp.read(6*1024*1024+1)
    if hashlib.sha256(raw).hexdigest()!=digest:return
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        if str(z['street'])!=street or str(z['rev'])!=rev:return
        origins,h=z['origin'],z['height']
        if len(origins) and h.shape==(len(origins),189,189) and origins.shape==(len(origins),3):
            return origins,h


def atlas():
    from city_routes import DIGEST as network
    p=st.BASE/FILE
    try:
        info=p.stat()
        return _read(p,(info.st_size,info.st_mtime_ns,info.st_ctime_ns),DIGEST,network,st.REV)
    except (ValueError,KeyError,OSError,RuntimeError):return


def supplemental():
    from city_routes import DIGEST as network
    p=st.BASE/EXTRA
    try:
        info=p.stat()
        return _read(p,(info.st_size,info.st_mtime_ns,info.st_ctime_ns),EXTRA_HASH,network,st.REV)
    except (ValueError,KeyError,OSError,RuntimeError):return


def clear_prefix(line,field,fixtures):
    """Check the off-graph part before committing to the first step."""
    from city_routes import blocked
    for a,b in zip(line,line[1:]):
        if a[3]!=TAG:break
        if blocked(a,b,fixtures,.48):return False
        if field is None:continue
        low,high=sorted((a[2],b[2]))
        indices=field.near(a[0],a[1],low,high,math.dist(a[:2],b[:2])+1.6)
        if len(indices) and not field.clear(indices,a[:2],b[:2],a[2],b[2],linear=True):return False
    return True


def activity(road,walls):
    # Prefer the original measured floor first, so existing routes replay
    # with the same coordinates when an additional floor pack is installed.
    result=detour(road,walls)
    if result is not None:return result
    extra=supplemental()
    if extra is not None:return detour(road,walls,bank=extra)


def deviation(graph,src,ends,barriers,height,*,legacy=False):
    """Return a supported prefix and the same destination node, or defer to A*."""
    if height is None or not barriers:return
    import city_routes as city
    import city_clearance as clearance
    from client import Stop
    try:base,terminal=graph.find(src,ends,barriers[:-1],height=height)
    except Stop:return
    walls=city.panels()+barriers
    if legacy:
        result=detour(base,walls)
        if result:return result,terminal
        return
    candidate=activity(base,walls)
    if not candidate:return
    try:bind(candidate)
    except Stop:return
    field=clearance.load(full=True) if clearance.installed() else None
    if clear_prefix(candidate,field,graph.fixtures):return candidate,terminal


def surface(bank,index,walls):
    origin,h=bank
    x,y,z=origin[index]
    raw=h[index]
    mask=raw!=-32768
    # Chart uses negative values as missing floor. Keep the 0.01 world-unit resolution.
    floor=np.where(mask,raw.astype(np.int32)+32768,-1)
    chart=gc.Chart(floor,mask,mask,np.zeros_like(mask),[x,y],len(mask)//2,index,PITCH)
    chart.base=float(z)-327.68
    for w in walls:
        chart.feet&=~chart.spot((w['x'],w['y']),w.get('radius',11)+.8)
    return chart


def matches(a,p,valid):
    q=lane.cell(a,*p[:2])
    return lane.inside(a,q) and valid[q] and abs(a.base+int(a.h[q])/100-p[2])<=28


def detour(road,walls,*,bank=None):
    if len(road)<4 or not walls:return
    from city_routes import blocked
    barrier=walls[-1]
    first=next((i for i in range(1,len(road)) if blocked(road[i-1],road[i],[barrier])),None)
    if first is None:return
    src=road[0]
    center=barrier['x'],barrier['y']
    if not 8.5<math.dist(center,src[:2])<=15:return
    if bank is None:bank=atlas()
    if bank is None:return
    origins,_=bank
    near=np.hypot(origins[:,0]-center[0],origins[:,1]-center[1])
    # Search only in the same patch. Rejoin past the far side with enough
    # space to resume normal walking without crossing the block again.
    ends=[]
    length=0.
    for j in range(1,len(road)-1):
        length+=math.dist(road[j-1][:2],road[j][:2])
        if length>47:break
        if j<=first or length<22 or road[j][3]>1:continue
        if math.dist(center,road[j][:2])<barrier.get('radius',11)+4:continue
        if any(blocked(u,v,[barrier],.5) for u,v in zip(road[j:],road[j+1:])):continue
        ends.append(j)
    if not ends:return
    for k in np.argsort(near,kind='stable'):
        if near[k]>24:break
        area=surface(bank,int(k),walls)
        safe=cv2.distanceTransform(area.feet.astype(np.uint8),cv2.DIST_L2,5)>2.1
        if not matches(area,src,safe):continue
        start=np.zeros_like(safe)
        start[lane.cell(area,*src[:2])]=True
        targets={}
        finish=np.zeros_like(safe)
        for j in ends:
            t=road[j]
            if not matches(area,t,safe):continue
            p=lane.cell(area,*t[:2])
            targets.setdefault(p,j)
            finish[p]=True
        if not targets:continue
        path=gc.connect(area.h,safe,start,finish,area.flora,limit=12500)
        if not path or len(path)>150:continue
        last=targets[path[-1]]
        prefix=[[*src[:3],TAG]]
        for p in path:
            prefix.append([float(area.x[p]),float(area.y[p]),round(area.base+int(area.h[p])/100,3),TAG])
        prefix.append([*road[last][:3],TAG])
        if any(blocked(u,v,walls,.5) for u,v in zip(prefix,prefix[1:])):continue
        if not all(lane.clear(area,area.feet,*u[:2],*v[:2]) for u,v in zip(prefix,prefix[1:])):continue
        return prefix+road[last+1:]


def bind(line):
    if line[0][3]!=TAG:return
    for loader in (atlas,supplemental):
        bank=loader()
        if bank is None:continue
        match=_bind(line,bank)
        if match is not None:return match
    ensure(False,'绕行段与局部地形不匹配')


def _bind(line,bank):
    n=next((i for i,p in enumerate(line) if p[3]!=TAG),len(line))
    ensure(3<=n<=152,'绕行段长度异常')
    # Overlapping tiles may describe different floors. Resolve the exact
    # height sequence and never bind just by the nearest horizontal position.
    origins,_=bank
    delta=np.hypot(origins[:,0]-line[0][0],origins[:,1]-line[0][1])
    # Several overlapping patches may agree on every centre cell. Prefer
    # one with enough surrounding floor to check the final keyboard pulse.
    tail=np.hypot(origins[:,0]-line[n-1][0],origins[:,1]-line[n-1][1])
    distance=np.maximum(delta,tail)
    for k in np.argsort(distance,kind='stable'):
        if distance[k]>math.sqrt(2)*(bank[1].shape[1]//2)*PITCH:break
        a=surface(bank,int(k),[])
        if not all(matches(a,p,a.feet) for p in line[:n]):continue
        if not all(abs(a.base+int(a.h[lane.cell(a,*p[:2])])/100-p[2])<.005 for p in line[1:n-1]):continue
        safe=cv2.distanceTransform(a.feet.astype(np.uint8),cv2.DIST_L2,5)>2.1
        if not all(safe[lane.cell(a,*p[:2])] for p in line[:n]):continue
        if all(lane.clear(a,a.feet,*p[:2],*q[:2]) for p,q in zip(line[:n-1],line[1:n])):return a
