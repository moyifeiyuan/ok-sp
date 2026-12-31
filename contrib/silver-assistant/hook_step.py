"""Closed-loop foot placement on one fixed hook's local landing surface."""
import math
from collections import deque
from functools import lru_cache
import hashlib
import json

import atlas_store as st
import hook_map
from atlas_cv import Fix

_DIGEST='1aa41bf31d892649ba3704d02196cd632506225ab9b7baa11429497734a7867a'
_FILE='hook-surface-v1.json'
KEYS=('D','SD','S','SA','A','WA','W','WD')


@lru_cache(maxsize=1)
def _load(path,stamp,rev,source,digest):
    if not path.is_file() or path.resolve()!=path or not 0<stamp[0]<=512000:return {}
    with path.open('rb') as stream:raw=stream.read(512001)
    if hashlib.sha256(raw).hexdigest()!=digest:return {}
    doc=json.loads(raw)
    if doc['rev']!=rev or doc['source']!=source:return {}
    return doc['entries']


def maps(m):
    if m.item!='chest_white' or m.access or not m.walkable or m.unlock_marker is not False:return {}
    try:
        p=st.BASE/_FILE
        s=p.stat()
        data=_load(p,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),st.REV,hook_map._GROUND_SHA,_DIGEST)
    except (OSError,RuntimeError,KeyError,TypeError,ValueError):
        return {}
    if not data:return {}
    result={}
    for leg in hook_map.approaches(m):
        key=leg['setup']
        row=data.get(m.id+'/'+key)
        if (row and leg.get('ground_preview') and row['target']==[m.x,m.y,m.z]
                and row['landing']==leg['landing']):
            result[key]=(leg,row)
    return result


class Surface:
    """Coordinates are local map pixels. No input, no inference of the current floor."""
    def __init__(self,row):
        self.fine=False
        self.max_duration=.27
        self.x,self.y=row['origin']
        self.pitch=row['pitch']
        self.heights={(x,y):z for x,y,z,_ in row['cells']}
        self.goals={(x,y)for x,y,z,visible in row['cells']if visible}
        self.available={(x,y) for x,y in self.heights if all(self.edge((x,y),q)
                        for q in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)))}
        self.goals.intersection_update(self.available)
        self.retarget(self.goals)

    def retarget(self,goals):
        # A view search may discard occluded positions but cannot add unsupported ones.
        self.goals.intersection_update(goals)
        self.cost={}
        # A diagonal cannot cross an unchecked corner or bridge a vertical step.
        todo=deque(sorted(self.goals))
        for p in todo:self.cost[p]=0
        while todo:
            p=todo.popleft()
            x,y=p
            for q in ((x+1,y),(x,y+1),(x-1,y),(x,y-1)):
                if q in self.available and q not in self.cost and self.edge(p,q):
                    self.cost[q]=self.cost[p]+1
                    todo.append(q)

    def edge(self,p,q):
        return p in self.heights and q in self.heights and abs(self.heights[p]-self.heights[q])<=1700

    def cell(self,x,y):
        return round((x-self.x)/self.pitch),round((y-self.y)/self.pitch)

    def distance(self,f):
        return self.cost.get(self.cell(f.x,f.y),math.inf)*self.pitch

    def safe(self,x,y):
        return self.cell(x,y) in self.cost

    def segment(self,f,x,y):
        n=max(1,math.ceil(math.hypot(f.x-x,f.y-y)/(.4*self.pitch)))
        if n>100:return False
        last=self.cell(f.x,f.y)
        if last not in self.cost:return False
        for i in range(1,n+1):
            q=self.cell(f.x+(x-f.x)*i/n,f.y+(y-f.y)*i/n)
            if q==last:continue
            if q not in self.cost or not self.edge(last,q):return False
            if last[0]!=q[0] and last[1]!=q[1]:
                if (last[0],q[1]) not in self.cost or (q[0],last[1]) not in self.cost:return False
            last=q
        return True

    def envelope(self,f,key,dx,dy,limit,blocks):
        import chest_routes as paths
        # Recorded short presses drift more with two keys held. Check both sides.
        diagonal=len(key)==2
        tests=((1.7,1.25),(min(limit,3.6),1.55),(limit,1.55),(limit,.95),(limit,.48)) if diagonal else ((.82,.85),(limit,.55))
        for length,radius in tests:
            for slip in (-radius,radius):
                x=f.x+dx*length-dy*slip
                y=f.y+dy*length+dx*slip
                if not self.segment(f,x,y):return False
                if blocks and paths.obstructed(f,[Fix(x,y,f.angle,1,0,0)],blocks):return False
        return True

    def step(self,f,blocks=(),failed=()):
        """Score a short forward sweep, allowing for drift and variable run speed."""
        import chest_routes as paths
        initial=self.distance(f)
        if not math.isfinite(initial) or not initial:return None
        choices=[]
        for i,key in enumerate(KEYS):
            if key in failed:continue
            angle=math.radians(f.angle+45*i)
            dx,dy=math.cos(angle),math.sin(angle)
            durations=(.06,.095,.125,.16,.215,.27) if self.fine else (.06,.095,.16,.215,.27)
            for duration in durations:
                if duration>self.max_duration:break
                limit=max(3.25,1.62+duration*18)
                x,y=f.x+dx*limit,f.y+dy*limit
                if not self.segment(f,x,y):break
                if blocks and paths.obstructed(f,[Fix(x,y,f.angle,1,0,0)],blocks):break
                if not self.envelope(f,key,dx,dy,limit,blocks):break
                hit=[]
                for drift in (-6,0,6):
                    a=angle+math.radians(drift)
                    u,v=math.cos(a),math.sin(a)
                    if drift:
                        ex,ey=f.x+u*limit,f.y+v*limit
                        if not self.segment(f,ex,ey):break
                        if blocks and paths.obstructed(f,[Fix(ex,ey,f.angle,1,0,0)],blocks):break
                    for d in (duration*10,duration*15+.4,limit):
                        cell=self.cell(f.x+u*d,f.y+v*d)
                        hit.append(self.cost.get(cell,math.inf)*self.pitch)
                if len(hit)!=9:break
                mean=sum(hit)/len(hit)
                if mean>=initial-.14 or max(hit)>initial+.6:continue
                # Avoid stopping one cell short on a lip without room for another tap.
                risk=0
                if self.fine and initial<7:
                    for speed in (11,15,18):
                        travel=speed*duration+.32
                        left=self.cost.get(self.cell(f.x+travel*dx,f.y+travel*dy),math.inf)*self.pitch
                        if 0<left<=.75 and not self.safe(f.x+(travel+3.25)*dx,f.y+(travel+3.25)*dy):
                            risk+=1.15
                tie=(-.12 if self.fine else .15)*duration
                choices.append((mean+.45*max(hit)+tie+(.5 if len(key)==2 else 0)+risk,duration,key,limit))
        if not choices:return None
        _,seconds,key,limit=min(choices)
        return key,seconds,limit
