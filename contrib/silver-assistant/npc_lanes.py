"""Optional local NPC curves. A single continuous arc may refine a ground detour."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import math
import numpy as np
import atlas_store as st
import chest_routes as paths

_NAME='npc-lanes-v1.npz'
_DIGEST='2f640f82aefcaf63a08d2c550420cb94249bbf7ee23485c8faff68ebf337d89a'


@lru_cache(maxsize=1)
def _load(path,rev,stamp,digest):
    if path.resolve()!=path or not path.is_file() or stamp[0]>3*1024*1024:return None
    with path.open('rb') as stream:data=stream.read(3*1024*1024+1)
    if sha256(data).hexdigest()!=digest:return None
    with np.load(BytesIO(data),allow_pickle=False) as src:
        if str(src['rev'])!=rev:return None
        pts,keys,offsets,rings=(src[k] for k in ('points','keys','offsets','rings'))
        pts.setflags(write=False)
        return pts,keys,offsets,rings


def index():
    try:
        path=st.BASE/_NAME
        s=path.stat()
        return _load(path,st.REV,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),_DIGEST)
    except (OSError,RuntimeError,ValueError,KeyError):
        return None


def _near(pts,offsets,f,radius):
    ds=(pts[:,0]-f.x)**2+(pts[:,1]-f.y)**2
    hits=np.flatnonzero(ds<=radius**2)
    nearest={}
    for i in hits[np.argsort(ds[hits],kind='stable')]:
        lane=int(np.searchsorted(offsets,i,side='right'))-1
        nearest.setdefault(lane,int(i))
    return nearest


def streets(f,radius=16):
    """Report distinct adjacent street centre lines. A point on one is not a floor fix."""
    data=index()
    if data is None:return []
    pts,keys,offsets,_=data
    out={}
    for lane,i in _near(pts,offsets,f,radius).items():
        key=str(keys[lane])
        x,y,z=map(float,pts[i])
        out.setdefault(key.split('-')[0],dict(lane=key,at=[round(x,2),round(y,2),round(z,1)],
                       gap_px=round(math.hypot(x-f.x,y-f.y),2),verified=False))
        if len(out)>=3:break
    return list(out.values())


def _arcs(pts,start,end,lo,hi,ring):
    if start==end:return
    a,b=sorted((start,end))
    forward=start<end
    # No stitching, even where lanes overlap. Only explicit closed loops can wrap.
    if b-a<=180:
        arc=pts[a:b+1]
        yield arc if forward else arc[::-1]
    if ring and hi-b+a-lo<=180:
        arc=np.concatenate((pts[b:hi],pts[lo:a+1]))
        yield arc[::-1] if forward else arc


def _corridor(f,m,arc,weights,panels):
    if len(arc)<10 or np.max(np.abs(arc[:,2]-m.z))>160 or np.ptp(arc[:,2])>160:return None
    lengths=np.linalg.norm(np.diff(arc[:,:2],axis=0),axis=1)
    if lengths.max()>4.01 or lengths.sum()<25 or lengths.sum()>f.distance(m)*1.25:return None
    if any(np.min((arc[:,0]-p['x'])**2+(arc[:,1]-p['y'])**2)<p['radius']**2 for p in panels):
        return None
    # The planner still owns every edge, both joins and all obstacle checks.
    # Only ordinary ground gets a small discount. Preserve A*'s unit lower bound.
    x,y=(arc[:,:2]//paths.STEP).astype(int).T
    open_road=(weights[y,x]<=4)&(weights[y,x]>1)
    if not open_road.any():return None
    x,y=x[open_road],y[open_road]
    biased=weights.copy()
    biased[y,x]=np.maximum(1.,weights[y,x]*.85)
    return biased


def _cost(f,line,weights):
    return sum(paths.segment_cost(a,b,weights) for a,b in zip([f]+line,line))


def suggest(f,m,baseline,blocks):
    """Compete against an actual existing A* route, never create permission to move."""
    if (not baseline or baseline[-1]!=m or getattr(m,'item',None) not in st.SIMPLE
            or not m.walkable or m.z is None or m.unlock_marker is not False or m.access
            or getattr(f,'count',0)<15 or not 0<=f.error<=.8 or not 42<=f.distance(m)<=260):return None
    data=index()
    if data is None:return None
    pts,keys,offsets,rings=data
    starts=_near(pts,offsets,f,10)
    if not starts:return None
    ends=_near(pts,offsets,m,64)
    if not ends:return None
    # Opposing lanes at different heights can look identical from above.
    for p in (f,m):
        close=pts[(pts[:,0]-p.x)**2+(pts[:,1]-p.y)**2<=10**2,2]
        if len(close) and np.max(np.abs(close-m.z))>160:return None
    from gate_route import index as gates
    doors=gates()
    if not doors:return None
    # A transient door blocks the suggestion only, never write a permanent wall.
    panels=[dict(x=r['points']['gate'][0],y=r['points']['gate'][1],radius=8) for r in doors.values()]
    weights=paths.cost_grid()
    limit=_cost(f,baseline,weights)
    max_length=paths.length(f,baseline)*1.06
    if not math.isfinite(limit):return None
    best=None
    for lane,i in list(starts.items())[:8]:
        if lane not in ends:continue
        for arc in _arcs(pts,i,ends[lane],*map(int,offsets[lane:lane+2]),rings[lane]):
            biased=_corridor(f,m,arc,weights,panels)
            if biased is None:continue
            line=paths.grid_route(f,m,blocks,biased)
            if not line or line==baseline or paths.length(f,line)>max_length or paths.obstructed(f,line,blocks):continue
            if any(paths.distance_to_line(p,a,b)<p['radius'] for p in panels
                   for a,b in zip([f]+line,line)):continue
            value=_cost(f,line,weights)
            if value<limit:
                limit=value
                best=str(keys[lane]),line
    return best
