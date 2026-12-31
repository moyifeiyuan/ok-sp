"""Short-horizon rerouting from measured motion, independent of map and goal type."""
from collections import deque
from heapq import heappop, heappush
from math import cos, sin, pi, radians, dist, isfinite
from time import monotonic

KEYS = ('D','SD','S','SA','A','WA','W','WD')
STEP = 6.0


def reliable(p):
    return (p.count >= 16 and 0 <= p.error <= .8
            and all(isfinite(v) for v in (p.x,p.y,p.angle)))


def direction(angle, key):
    a = radians(angle) + KEYS.index(key)*pi/4
    return cos(a),sin(a)


class LocalDetour:
    """One waypoint only. Stalled directions expire and never alter global map data."""
    def __init__(self, clock=monotonic):
        self.clock = clock
        self.hits = deque(maxlen=20)
        self.recent_stops = deque(maxlen=3)
        self.trail = deque(maxlen=32)
        self.last_move=None
        self.wall = None
        self.views = None

    def see(self,p,frame):
        """Called only for ordinary walking, with the exact frame that yielded p."""
        if self.views is None:
            from landmark_memory import ViewTrail
            self.views=ViewTrail(self.clock)
        if reliable(p):self.views.see(p,frame)
        else:self.views.clear()

    def loop_exits(self,p):
        """Directions already taken on a round trip. A return is not a wall."""
        # Once views are available, a coordinate alone cannot certify a return.
        if self.views is not None:
            return self.views.recall(p,STEP).exits
        if (not reliable(p) or self.last_move is None or
                not 0<=self.clock()-self.last_move<90 or len(self.trail)<4):
            return ()
        here=p.x,p.y
        # On returning to an old neighbourhood, look along the first few
        # metres of the old exit. Ignore jitter, a turn in place and short slides.
        path=list(self.trail)
        exits=[]
        for i,a in enumerate(path[:-3]):
            if dist(a,here)>STEP*.70:continue
            tail=path[i+1:]
            if max(dist(here,b) for b in tail)<STEP*1.65:continue
            far=next((b for b in tail if dist(a,b)>=STEP),None)
            if far is None:continue
            d=dist(a,far)
            v=(far[0]-a[0])/d,(far[1]-a[1])/d
            if not any(x*v[0]+y*v[1]>.85 for x,y in exits):
                exits.append(v)
        return tuple(exits)

    def revisit(self, p):
        if self.views is None:
            return bool(self.loop_exits(p))
        seen=self.views.recall(p,STEP)
        return bool(seen.exits or seen.stalled)

    def snapshot(self, p, goal, stamp):
        now=self.clock()
        return dict(goal=[goal.x,goal.y],at=[p.x,p.y],stamp=stamp,
                    hits=[[a,b,now-t] for a,b,t in self.hits if 0<=now-t<22],
                    trail=list(self.trail) if self.last_move is not None and 0<=now-self.last_move<90 else [],wall=self.wall if self.hits and now-self.hits[-1][2]<22 else None)

    def restore(self, data, p, goal, stamp):
        """Caller has independently verified scene and account. Freeze short-term memory during a pause."""
        if not isinstance(data,dict) or not reliable(p):return False
        try:
            if (not 0<=stamp-data['stamp']<300 or data['goal']!=[goal.x,goal.y]
                    or not dist(data['at'],(p.x,p.y))<3):return False
            def pair(v):
                x,y=map(float,v)
                if not all(map(isfinite,(x,y))):raise ValueError
                return (x,y)
            now=self.clock()
            hits=[(pair(a),pair(b),now-age) for a,b,age in data['hits'] if 0<=age<22]
            if not isinstance(data['trail'],list) or len(data['trail'])>32:return False
            trail=list(map(pair,data['trail']))
            if any(dist(a,b)>28 for a,b in zip(trail,trail[1:])):return False
            wall=data['wall']
            if wall:
                origin,axis,side=wall
                wall=pair(origin),pair(axis),pair(side)
            if not hits and len(trail)<4:return False
        except (ValueError,KeyError,TypeError,OverflowError):
            return False
        if self.views is not None:self.views.clear()
        self.hits.clear()
        self.recent_stops.clear()  # No short-lived preferences across a pause.
        self.hits.extend(hits)
        self.trail.clear()
        self.trail.extend(trail)
        self.wall=wall if hits else None
        self.last_move=now if trail else None
        return True

    def observe(self, p, q, key):
        if not reliable(p) or not reliable(q) or p.distance(q)>26:
            self.hits.clear()
            self.recent_stops.clear()
            self.trail.clear()
            self.last_move=None
            if self.views is not None:self.views.clear()
            self.wall=None
            return
        v = direction(p.angle,key)
        if self.views is not None:self.views.moved(p,q,v)
        ahead = (q.x-p.x)*v[0]+(q.y-p.y)*v[1]
        moved=p.distance(q)
        # A few nearby failed pushes discourage the same heading for one edge only.
        # They never mark terrain as blocked. A successful push cancels matching warnings.
        if ahead>2.5:
            for i,h in enumerate(self.recent_stops):
                if h and dist(h[0],(p.x,p.y))<12 and h[1][0]*v[0]+h[1][1]*v[1]>=.70:
                    self.recent_stops[i]=None
        self.recent_stops.append(((p.x,p.y),v,self.clock()) if moved<1.05 else None)
        if moved>=1.6:
            now=self.clock()
            if self.last_move is not None and not 0<=now-self.last_move<90:
                self.trail.clear()
            self.last_move=now
            self.trail.append((p.x,p.y))
        if self.wall and (not self.hits or self.clock()-self.hits[-1][2]>=22):
            self.wall=None
        if self.wall:
            origin,axis,side=self.wall
            crossed=(q.x-origin[0])*axis[0]+(q.y-origin[1])*axis[1]
            if crossed>3.5 or dist(origin,(q.x,q.y))>45:
                self.wall=None
            elif moved<1.6 and sum(a*b for a,b in zip(side,v))>.82:
                self.wall=origin,axis,(-side[0],-side[1])
        if moved<1.6 and ahead<1.25:
            self.hits.append(((p.x,p.y),v,self.clock()))
        elif 1.6<=moved<=6 and 0<=ahead<moved*.55:
            # Sliding: motion reveals the tangent, rejected input its inward normal.
            tx,ty=(q.x-p.x)/moved,(q.y-p.y)/moved
            axis=(-ty,tx) if -ty*v[0]+tx*v[1]>0 else (ty,-tx)
            self.hits.append(((q.x,q.y),axis,self.clock()))
            if not self.wall:
                self.wall=((q.x,q.y),axis,(tx,ty))
        elif ahead>2.5:
            self.hits = deque((h for h in self.hits if not self.blocks(h,(p.x,p.y),v)),maxlen=20)

    @staticmethod
    def blocks(hit, point, v):
        origin,axis,_ = hit
        return dist(origin,point)<STEP*.9 and axis[0]*v[0]+axis[1]*v[1]>.60

    def cautions(self,p):
        if not reliable(p):return ()
        now=self.clock()
        return tuple(h[1] for h in self.recent_stops if h and 0<=now-h[2]<10 and dist(h[0],(p.x,p.y))<12)

    def choose(self, p, target, allowed, *, first_keys=KEYS, preview_caution=False):
        """A* in a camera-aligned local grid. Rebuild at each new pose, execute one edge."""
        if not reliable(p):
            return None
        now=self.clock()
        active=[h for h in self.hits if 0<=now-h[2]<22]
        exits=self.loop_exits(p)
        stalled=self.views.recall(p,STEP).stalled if self.views is not None else ()
        if not active and not exits and not stalled:
            return None
        # Experimental bias is only requested in the independent comparison pass.
        warnings=self.cautions(p) if preview_caution else ()
        recent=list(self.trail)[-12:]
        axes=[direction(p.angle,k) for k in KEYS]
        offsets=[(round(cos(i*pi/4)),round(sin(i*pi/4))) for i in range(8)]
        start=(0,0)
        def point(tile):
            x,y=tile
            return (p.x+STEP*(axes[0][0]*x+axes[2][0]*y),
                    p.y+STEP*(axes[0][1]*x+axes[2][1]*y))
        goal=(target.x,target.y)
        queue=[(0.,0.,start,'')]
        best={start:0.}
        candidates=[]
        while queue:
            _,cost,pos,first=heappop(queue)
            if cost>best[pos]:continue
            a=point(pos)
            distance=dist(a,goal)
            if first and (distance<=STEP*.7 or max(map(abs,pos))==5):
                candidates.append((cost+distance,first))
                if distance<=STEP*.7:break
                continue
            for key,v,(dx,dy) in zip(KEYS,axes,offsets):
                if not first and key not in first_keys:continue
                nxt=(pos[0]+dx,pos[1]+dy)
                if nxt==start or any(self.blocks(h,a,v) for h in active):continue
                b=point(nxt)
                if not allowed(a,b):continue
                # A diagonal cannot cut a blocked corner.
                if dx and dy and not all(allowed(a,point(t)) for t in
                        ((pos[0]+dx,pos[1]),(pos[0],pos[1]+dy))):continue
                penalty=sum(7. for old in recent if dist(b,old)<STEP*.85)
                if not first and any(x*v[0]+y*v[1]>=.70 for x,y in warnings):
                    penalty+=STEP
                if not first and any(x*v[0]+y*v[1]>.68 for x,y in exits):
                    # Soft cost: an only exit can still be used, even after backtracking.
                    penalty+=4*STEP
                if not first and any(x*v[0]+y*v[1]>.92 for x,y in stalled):
                    # A previous failed push in the same view is not a permanent wall.
                    penalty+=5*STEP
                if self.wall and not first:
                    origin,normal,side=self.wall
                    along=v[0]*side[0]+v[1]*side[1]
                    # Do not immediately turn back toward the goal along the same wall.
                    if along<-.28:penalty+=24
                    if along>.65:penalty-=min(2.,dist(a,b)*.3)
                new=cost+dist(a,b)+penalty
                if new>=best.get(nxt,float('inf')):continue
                best[nxt]=new
                heappush(queue,(new+dist(b,goal),new,nxt,first or key))
        return min(candidates)[1] if candidates else ''
