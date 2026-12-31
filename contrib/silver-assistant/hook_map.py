"""Local fixed hook landmarks. A prompt by itself never identifies a rail or its landing."""
from functools import lru_cache
from hashlib import sha256
import json
import math
from zipfile import BadZipFile

import numpy as np
import atlas_store as st
from client import Stop

_FILE='fixed-hooks-v1.json'
_SHA='fd02a022c0b275220a8aeb4db5f6b5fb9b9572f3957a3b474f01614116710590'


@lru_cache(maxsize=2)
def _load(path,rev,stamp,digest):
    if not path.is_file() or path.resolve()!=path or not 0<stamp[0]<=65536:return None
    with path.open('rb') as stream:raw=stream.read(65537)
    if sha256(raw).hexdigest()!=digest:return None
    data=json.loads(raw)
    if data['version']!=1 or data['revision']!=rev:return None
    if path.name==_FILE:
        return tuple((key,kind,tuple(hit),tuple(land)) for key,(kind,hit,land) in data['entries'].items())
    return data


def _read(name,digest):
    try:
        path=st.BASE/name
        s=path.stat()
        return _load(path,st.REV,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),digest)
    except (OSError,RuntimeError,KeyError,TypeError,ValueError):
        return None


_GROUND='hook-ground-v1.json'
_GROUND_SHA='467a83f4c6aef93fd8ad924f0989a4d7e7b0108481093ac8d64b00a5b82f70bc'


def _ground(m):
    # Bind each link to one exact chest, landing, and revision of the hook table.
    if (m.item!='chest_white' or not m.walkable or m.access or m.z is None
            or m.unlock_marker is not False):return {}
    data=_read(_GROUND,_GROUND_SHA)
    if not data or data.get('hooks')!=_SHA:return {}
    return {key:(landing,span,path) for key,(target,landing,span,path) in data['entries'].get(m.id,{}).items()
            if target==[m.x,m.y,m.z]}


def index():
    return _read(_FILE,_SHA) or ()


# These two connections use the existing observed landings, not proximity to a marker.
_ROUTES={'SP2998':('explore_calibrate',3446,627,'30209',(3481,607)),
         'SP3259':('chest_safe',3712,1064.5,'80065',(3665,1069))}


def approaches(m):
    route=_ROUTES.get(m.id)
    if route and (m.item,m.x,m.y)!=route[:3]:route=None
    ground=_ground(m)
    if not m.walkable or (not route and not ground and m.item not in st.PUZZLES and
            (m.item not in st.CHESTS or m.access not in ('upper','roof','interior'))):return []
    candidates=[]
    for key,kind,aim,land in index():
        d=math.hypot(m.x-land[0],m.y-land[1])
        known=bool(route and key==route[3] and math.dist(land[:2],route[4])<=2)
        if not known and (route or d>40 or m.z is not None and abs(m.z-land[2])>160):continue
        item=dict(setup=key,kind=kind,aim=list(aim),landing=list(land),
                  scripted=known,remaining_px=round(d,2),verified=False,connected=False)
        if ground:
            if key not in ground:continue
            landing,span,path=ground[key]
            if landing!=list(land):continue
            item['ground_preview']=dict(length_px=list(span),positions=[list(p) for p in path],
                                        simulated=True,executable=False)
        candidates.append(item)
    return sorted(candidates,key=lambda r:(r['remaining_px'],r['setup']))[:3]


def bearing(f,xy):
    yaw=math.degrees(math.atan2(xy[1]-f.y,xy[0]-f.x))
    return (yaw-(f.angle-90)+180)%360-180


def plausible(f,x):
    # Screen X only rules out the opposite side. No calibrated projection or floor is assumed.
    result=[]
    for key,kind,aim,land in index():
        d=math.hypot(f.x-aim[0],f.y-aim[1])
        if not 5<=d<=32:continue
        turn=bearing(f,aim)
        if abs(turn)>70 or (abs(x-960)>90 and abs(turn)>6 and turn*(x-960)<0):continue
        result.append(dict(setup=key,kind=kind,aim=list(aim),landing=list(land),
                           gap_px=round(d,2),turn_degrees=round(turn,1),verified=False))
    return sorted(result,key=lambda item:(item['gap_px'],item['setup']))


def recognized(first,second,ref):
    """Match calibrated F key, label, four corners and exact OCR in both fresh views."""
    from prism_task import hook_at,hook_text
    from vision import same_spot
    region=(40,10,1878,951)
    a=hook_at(first,ref,region=region)
    if not a:return None
    b=hook_at(second,ref,region=region)
    if not b or math.dist(a,b)>3:return None
    x,y=b
    if not same_spot(first,second,(x+34,y+14),33,14):return None
    if not hook_text(first,*a) or not hook_text(second,*b):return None
    return x+31,y+69


def observe(first,second,f,g):
    from vision import exploring
    from prism_task import profile,with_key
    if any(not isinstance(a,np.ndarray) or a.shape!=(1080,1920,3) or a.dtype!=np.uint8
           for a in (first,second)):return None
    if (not all(p.count>=14 and 0<=p.error<=.8 and math.isfinite(p.angle) for p in (f,g))
            or not f.distance(g)<=1 or abs((f.angle-g.angle+180)%360-180)>2
            or np.array_equal(first[:1000],second[:1000])
            or not exploring(first) or not exploring(second)):return None
    try:ref=with_key(profile())
    except (Stop,OSError,ValueError,TypeError,KeyError,BadZipFile):return None
    center=recognized(first,second,ref)
    if not center:return None
    before=plausible(f,center[0])
    after=plausible(g,center[0])
    unique=len(before)==len(after)==1 and before[0]['setup']==after[0]['setup']
    return dict(key='F',text='钩索',center=list(center),candidates=after[:3],count=len(after),
                suggested_setup=after[0]['setup'] if unique else None,
                rail_verified=False,landed=False,interacted=False)


def check_landing(setup,expected,first,second,radius):
    """Optional cross-check of the two established scripted landings. Never grant a transition."""
    row=next((row for row in index() if row[0]==setup),None)
    if not row:return
    landing=row[3][:2]
    if math.dist(landing,expected)>2 or any(not math.dist((p.x,p.y),landing)<radius for p in (first,second)):
        raise Stop('钩索落点与本机同版地标冲突，保留待核验，未继续')
