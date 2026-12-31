"""Local walks to an observation point before trying a fixed hook. No input or interaction here."""
import hashlib
import json
import math
from functools import lru_cache

import atlas_store as st
import hook_map
import hook_step as hs
from atlas_cv import Fix

_FILE='hook-views-v1.json'
_DIGEST='47ff8f16f58c1f1dcba3efcfa66d5a04972036f4159bd35238ea4d106ce8a1db'


@lru_cache(maxsize=1)
def _load(path,stamp,digest,rev,source):
    if not path.is_file() or path.resolve()!=path or not 0<stamp[0]<=512000:return {}
    with path.open('rb') as f:raw=f.read(512001)
    if hashlib.sha256(raw).hexdigest()!=digest:return {}
    obj=json.loads(raw)
    if obj['version']!=1 or obj['rev']!=rev or obj['source']!=source:return {}
    return obj['entries']


def table():
    p=st.BASE/_FILE
    try:
        s=p.stat()
        return _load(p,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),_DIGEST,st.REV,hs._DIGEST)
    except (TypeError,ValueError,KeyError,RuntimeError,OSError):return {}


def charts(m,choices):
    if not choices or not m.walkable or m.item!='chest_white' or m.access or m.unlock_marker is not False:return {}
    data=table()
    result={}
    for key,(leg,landing) in choices.items():
        row=data.get(m.id+'/'+key)
        if not row:continue
        if (row['target']==landing['target']==[m.x,m.y,m.z] and row['aim']==leg['aim']
                and row['landing']==leg['landing']==landing['landing'] and key==leg['setup']):
            result[key]=row
    return result


def summary(row):
    s=hs.Surface(row)
    if not s.goals:return None
    mid=tuple(sum(a)/len(s.goals) for a in zip(*s.goals))
    center=min(s.goals,key=lambda p:(math.dist(p,mid),p))
    x,y=center
    return dict(positions=len(s.goals),example=[round(s.x+x*s.pitch,3),round(s.y+y*s.pitch,3),
                s.heights[center]/100],street_cells=sum(tuple(p) in s.cost for p in row['npc']),
                simulated=True,verified=False)


def pose(surface,p,angle):
    return Fix(surface.x+p[0]*surface.pitch,surface.y+p[1]*surface.pitch,angle,1.36,20,.3)


def corridor(aim,origin,key,others):
    # Filter out any other hook compatible with either side of the screen. Retest live at the key.
    if abs(hook_map.bearing(origin,aim))>38:return False
    for other,_,point,_ in others:
        gap=math.hypot(point[0]-origin.x,point[1]-origin.y)
        if other!=key and 4<=gap<=33 and abs(hook_map.bearing(origin,point))<=73:return False
    return True


def views(row,key,angle,missed,blocks):
    s=hs.Surface(row)
    aim=row['aim']
    entries=hook_map.index()
    if not any(k==key and list(a)==aim and list(b)==row['landing'] for k,_,a,b in entries):return None
    others=[v for v in entries if v[0]!=key and math.dist(v[2][:2],aim[:2])<66]
    allowed=set()
    for p in s.goals:
        f=pose(s,p,angle)
        if any(math.hypot(x-f.x,y-f.y)<3.25 for x,y in missed):continue
        if any(math.hypot(f.x-b['x'],f.y-b['y'])<b.get('radius',11) for b in blocks):continue
        if corridor(aim,f,key,others):allowed.add(p)
    if not allowed:return None
    s.retarget(allowed)
    s.fine=True
    return s


def simulate(s,f,blocks,speed):
    for i in range(13):
        if s.distance(f)==0:return i
        if i==12:break
        step=s.step(f,blocks)
        if not step:break
        key,duration,_=step
        distance=speed*duration+.32
        angle=math.radians(f.angle+45*hs.KEYS.index(key))
        f=Fix(f.x+distance*math.cos(angle),f.y+distance*math.sin(angle),f.angle,1.36,20,.3)
    return None


def pace(s,f,blocks,remaining):
    # Shorten the allowed stride when the usual step can strand us just before a narrow view.
    for fine,cap in ((True,.27),(True,.215),(True,.16),(True,.125),(False,.27)):
        s.fine=fine
        s.max_duration=cap
        for speed in (11,15,18):
            count=simulate(s,f,blocks,speed)
            if count is None or count>remaining:break
        else:return True
    return False


def select(f,m,choices,rows,blocks,*,key=None,missed=(),remaining=12):
    """Only divert on locally connected footing, with a feasible exit after landing."""
    import chest_hook
    if not chest_hook.good(f) or not 12<=f.distance(m)<=96:return None
    for k,row in rows.items():
        if key and k!=key:continue
        if math.hypot(f.x-row['aim'][0],f.y-row['aim'][1])>62:continue
        s=views(row,k,f.angle,missed,blocks)
        if not s or not s.safe(f.x,f.y) or s.distance(f)>26:continue
        leg,landing=choices[k]
        if not chest_hook.can_finish(hs.Surface(landing),leg,f.angle,blocks):continue
        if pace(s,f,blocks,remaining):return k,s
    return None


def intercept(f,m,key,seconds,blocks):
    """An ordinary step can pass through a small viewing area. Only shorten the same key press."""
    import chest_hook
    if (seconds<.48 or key not in hs.KEYS or not 12<=f.distance(m)<=112
            or not chest_hook.good(f)):return seconds
    choices=hs.maps(m)
    phi=math.radians(f.angle+45*hs.KEYS.index(key))
    dx,dy=math.cos(phi),math.sin(phi)
    def project(seconds,speed):
        return Fix(f.x+dx*speed*seconds,f.y+dy*speed*seconds,f.angle,f.scale,f.count,f.error)
    for k,row in charts(m,choices).items():
        if math.hypot(f.x-row['aim'][0],f.y-row['aim'][1])>50:continue
        s=views(row,k,f.angle,(),blocks)
        if not s or s.safe(f.x,f.y):continue
        # These projected positions may adjust the sampling interval, never authorize a hook.
        def score(t):
            center=project(t,11.8)
            costs=[s.distance(project(t,v)) for v in (10,11.8,14)]
            return (sum(q==0 for q in costs),sum(math.isfinite(q) for q in costs),
                    -s.distance(center),-t)
        best=max([seconds]+[.25+.05*i for i in range(18) if .25+.05*i<seconds-.08],key=score)
        votes,standing,*_=score(best)
        if best==seconds or votes<1 or standing<2 or score(best)[:3]<=score(seconds)[:3]:continue
        if s.distance(project(best,11.8))!=0:continue
        leg,landing=choices[k]
        if chest_hook.can_finish(hs.Surface(landing),leg,f.angle,blocks):return best
    return seconds
