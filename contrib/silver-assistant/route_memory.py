"""Map-local, directed detours. Learn coordinates only after a successful reroute."""
import json
import math
import time

from atlas_store import write_json

MAX_AGE=7*86400

def coordinate(p):
    return (type(p) is list and len(p)==2 and
            all(type(v) in (int,float) and 0<=v<limit for v,limit in zip(p,(6144,4096))))

def valid(item,now):
    if not isinstance(item,dict):return False
    route=item.get('via')
    stamp=item.get('stamp')
    dest=item.get('to')
    if (type(stamp) not in (int,float) or not 0<=now-stamp<MAX_AGE or not coordinate(dest) or
            type(route) is not list or not 3<=len(route)<=28 or not all(map(coordinate,route))):
        return False
    distance=math.dist(route[0],dest)
    steps=[math.dist(a,b) for a,b in zip(route,route[1:])]
    return (16<=distance<=135 and math.dist(route[-1],dest)<=6 and max(steps)<=26
            and sum(steps)<=min(184,2.1*distance+30))

def load(path):
    try:
        if path.stat().st_size>160000:return []
        items=json.loads(path.read_text('utf8'))
        now=time.time()
        if isinstance(items,list):return [r for r in items[-64:] if valid(r,now)]
    except (OSError,ValueError,RecursionError):
        pass
    return []

def save(path,items):
    try:write_json(path,items[-64:])
    except OSError:pass

def store(path,coords,end):
    if not coords or len(coords)>60:return False
    trail=[]
    for p in coords:
        if not coordinate(p):return False
        if not trail or math.dist(p,trail[-1])>=3:trail.append(p)
    if trail and trail[-1]!=coords[-1]:trail.append(coords[-1])
    now=time.time()
    record=dict(stamp=now,via=trail,to=end)
    if not valid(record,now):return False
    items=[r for r in load(path) if r['to']!=end or math.dist(trail[0],r['via'][0])>12]
    save(path,items+[record])
    return True

def find(path,start,end):
    choices=(r for r in reversed(load(path)) if r['to']==end and math.dist(start,r['via'][0])<=10)
    return min(choices,key=lambda r:math.dist(start,r['via'][0]),default=None)

def forget(path,record):
    save(path,[r for r in load(path) if r!=record])

def pivots(start,record):
    pts=record['via']
    if math.dist(start,pts[0])>10:return []
    # Preserve corners. Replace only an almost straight chain with a shorter list of fixes.
    result=[]
    i=0
    while i<len(pts)-1:
        j=i+1
        while j+1<len(pts):
            a,b=pts[i],pts[j+1]
            if math.dist(a,b)>23:break
            dx,dy=b[0]-a[0],b[1]-a[1]
            length=math.hypot(dx,dy)
            if length<4:break
            inner=pts[i+1:j+1]
            if any(abs(dx*(p[1]-a[1])-dy*(p[0]-a[0]))>length*2.5 or
                   not 0<=(p[0]-a[0])*dx+(p[1]-a[1])*dy<=length**2 for p in inner):break
            j+=1
        if j<len(pts)-1 and math.dist(pts[j],record['to'])>6:result.append(pts[j])
        i=j
    return result
