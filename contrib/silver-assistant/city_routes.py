"""Offline street routing. NPC tracks and approximate street joins are not floor proofs."""
from functools import lru_cache
from collections import Counter
import math,heapq,hashlib
from io import BytesIO
import numpy as np
import cv2
import atlas_store as st
import chest_routes as paths
import gate_route as gates
import npc_lanes as npc
import grid_lane as lane
import grid_carry as gc
from growth import ensure
from client import Stop

FILE='city-npc-v1.npz'
DIGEST='f18d1faf8e16986930dab3f9b2b1c0ce8777b9784e955d801372079257df0e1a'


def panels():
    entries=gates.index()
    ensure(entries,'未核实电门索引')
    return [dict(x=q['points']['gate'][0],y=q['points']['gate'][1],radius=8.25,kind='panel')
            for q in entries.values()]


OBSTACLES='street-obstacles-v1.npz'
OBSTACLE_HASH='5f45e9008a195ebf91cacaba91b9fdf66925cd7da3cabe6e172270988490c727'


@lru_cache(maxsize=2)
def _obstacles(path,stamp,digest,rev,network):
    if path.resolve()!=path or not 0<stamp[0]<=65536:return ()
    with path.open('rb') as fp:raw=fp.read(65537)
    if hashlib.sha256(raw).hexdigest()!=digest:return ()
    with np.load(BytesIO(raw),allow_pickle=False) as db:
        if str(db['rev'])!=rev or str(db['network'])!=network:return ()
        rows=db['obs']
        if (rows.ndim!=2 or rows.shape[1]!=5 or len(rows)>512 or not np.isfinite(rows).all()
                or np.any(rows[:,2]<=0) or np.any(rows[:,2]>12) or np.any(rows[:,3]>rows[:,4])):return ()
        return tuple(dict(x=x,y=y,radius=r,bottom=lo,top=hi) for x,y,r,lo,hi in rows.tolist())


def obstacles():
    # Older map packs have no overlay. New routes requiring it check separately.
    p=st.BASE/OBSTACLES
    try:
        s=p.stat()
        return _obstacles(p,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),OBSTACLE_HASH,st.REV,DIGEST)
    except (OSError,ValueError,KeyError,RuntimeError):return ()


def overlaps(w,low,high):
    # Map x/y are in pixels. Heights and the assumed body height are in cm.
    return w['top']>=low-18 and w['bottom']<=high+175+18


def blocked(a,b,walls,margin=0.):
    # If already near a panel only motion strictly away from its centre is allowed.
    dx,dy=b[0]-a[0],b[1]-a[1]
    for w in walls:
        x,y=a[0]-w['x'],a[1]-w['y']
        r=w.get('radius',11)+margin
        if abs(x)>abs(dx)+r or abs(y)>abs(dy)+r:continue
        if ('bottom' in w and len(a)>=3 and len(b)>=3
                and not overlaps(w,min(a[2],b[2]),max(a[2],b[2]))):continue
        dot=x*dx+y*dy
        if x*x+y*y<r*r:
            if dot<=0:return True
        else:
            t=min(1.,max(0.,-dot/max(.00001,dx*dx+dy*dy)))
            if (x+t*dx)**2+(y+t*dy)**2<r*r:return True
    return False


class Streets:
    def __init__(self,p,edges,ranks,*,fixtures=(),solid=frozenset()):
        self.p=p.astype(float)
        self.ranks=ranks
        self._loops=None
        self._check_joins=bool(solid)
        self.edges=edges
        self.adj=[[] for _ in self.p]
        u,v,k=edges.T
        delta=self.p[u]-self.p[v]
        length=np.linalg.norm(delta[:,:2],axis=1)
        costs=length*np.array([1.,1.25,1.25,1.65])[k]+.015*abs(delta[:,2])+4*(k==1)+.001
        for e,((i,j,t),cost) in enumerate(zip(edges.tolist(),costs.tolist())):
            self.adj[i].append((j,cost,e,t))
            self.adj[j].append((i,cost,e,t))

        self.edge_reach=max(12.,float(length.max(initial=0.)))
        self.fixtures=tuple(fixtures)
        ensure(all(type(i) is int and 0<=i<len(edges) for i in solid),'受阻边与街道路网不符')
        self.fixed_ban=self.exclusions(self.fixtures)|solid

    def anchors(self,xy,radius):
        d2=(self.p[:,0]-xy[0])**2+(self.p[:,1]-xy[1])**2
        ix=np.flatnonzero((d2<=radius**2)&(self.ranks>=0))
        return [(int(i),math.sqrt(d2[i])) for i in ix[np.argsort(d2[ix],kind='stable')]]

    def exclusions(self,walls):
        if not walls:return set()
        ban=set()
        for w in walls:
            d=(self.p[:,0]-w['x'])**2+(self.p[:,1]-w['y'])**2
            for i in np.flatnonzero(d<(w.get('radius',11)+self.edge_reach)**2):
                for j,_,e,_ in self.adj[i]:
                    if blocked(self.p[i],self.p[j],[w]):ban.add(e)
        return ban

    def connector(self,src,height,barriers):
        # Negative ranks represent individual street connectors, not general
        # spawn anchors. Rejoin only after a measured stall on a unique strip.
        if height is None or not barriers:return []
        w=barriers[-1]
        if w.get('radius')!=8 or not 11.5<=math.dist(src[:2],(w['x'],w['y']))<=14.5:return []
        d2=(self.p[:,0]-src[0])**2+(self.p[:,1]-src[1])**2
        ids=np.flatnonzero((d2<=1.14**2)&(self.ranks<0)&(abs(self.p[:,2]-height)<=12.))
        if len(ids)==0 or len(np.unique(self.ranks[ids]))!=1:return []
        i=int(ids[d2[ids].argmin()])
        edges=self.adj[i]
        if len(edges)!=2 or any(t not in (2,3) for _,_,_,t in edges):return []
        if any(e in self.fixed_ban for _,_,e,_ in edges):return []
        return [(i,math.sqrt(d2[i]))]

    def loop_ends(self):
        # An NPC circuit can have two distinct endpoint IDs at the identical
        # world position. Only join a complete, unbranched trace back to itself.
        if self._loops is not None:return self._loops
        ranks=self.ranks
        starts=np.r_[0,np.flatnonzero(ranks[1:]!=ranks[:-1])+1]
        stops=np.r_[starts[1:],len(ranks)]
        counts=Counter(int(ranks[i]) for i in starts)
        pairs={}
        for lo,stop in zip(starts.tolist(),stops.tolist()):
            rank=int(ranks[lo])
            hi=stop-1
            if rank<0 or counts[rank]!=1 or hi-lo<3:continue
            if not np.array_equal(self.p[lo],self.p[hi]):continue
            if any(j==hi for j,_,_,_ in self.adj[lo]):continue
            for i in range(lo,stop):
                links=sorted(j for j,_,_,t in self.adj[i] if t==0)
                if links!=([i-1] if i>lo else [])+([i+1] if i<hi else []):break
            else:
                pairs[lo]=hi
                pairs[hi]=lo
        self._loops=pairs
        return pairs

    def find(self,src,ends,barriers,*,height=None):
        return self._search(src,ends,barriers,height,None)

    def _search(self,src,ends,barriers,height,loops):
        around=self.anchors(src,15) or self.connector(src,height,barriers)
        ensure(around and ends,'街道起点或终点附近没有可衔接的轨迹')
        first=around[0][1]
        layers=[self.p[i,2] for i,d in around if d<first+4]
        ensure(height is not None or max(layers)-min(layers)<115,'起点有重叠楼层，暂停跨区行走')
        z=height if height is not None else float(self.p[around[0][0],2])
        walls=panels()+barriers+list(self.fixtures)
        start={i:d*2.5 for i,d in around if d<=first+6 and abs(self.p[i,2]-z)<70
               and not blocked((*src[:2],z),self.p[i],walls)}
        if start and barriers and height is not None and self._check_joins:
            # The approach to a vertex is not a graph edge. Check its own
            # swept volume before accepting a parallel track across a wall.
            import city_clearance
            field=city_clearance.load(full=True)
            for i in list(start):
                dest=self.p[i]
                low,high=sorted((z,dest[2]))
                ids=field.near(*src[:2],low,high,math.dist(src[:2],dest[:2])+1.6)
                if len(ids) and not field.clear(ids,src[:2],dest[:2],z,dest[2],linear=True):
                    del start[i]
        ensure(start,'起点无法安全接入街道')
        ban=self.exclusions(barriers)|self.fixed_ban
        tx,ty=self.p[next(iter(ends)),:2]
        h=np.hypot(self.p[:,0]-tx,self.p[:,1]-ty)
        radius=max(h[i] for i in ends)
        h=np.maximum(0.,h-radius).tolist()
        prev={};best=start.copy()
        todo=[(cost+h[i],cost,i) for i,cost in start.items()]
        heapq.heapify(todo)
        winner=None
        bound=math.inf
        while todo:
            estimate,paid,i=heapq.heappop(todo)
            if estimate>=bound:break
            if paid!=best[i]:continue
            if i in ends and paid+ends[i]<bound:
                winner,bound=i,paid+ends[i]
            for j,cost,e,t in self.adj[i]:
                total=paid+cost
                if total>=best.get(j,math.inf) or e in ban:continue
                prev[j]=i,t
                best[j]=total
                heapq.heappush(todo,(total+h[j],total,j))
            if loops and i in loops:
                j=loops[i]
                # No step, height change or new geometry at the shared endpoint.
                if paid<best.get(j,math.inf):
                    prev[j]=i,-1
                    best[j]=paid
                    heapq.heappush(todo,(paid+h[j],paid,j))
        if winner is None and loops is None and height is not None and barriers:
            # Keep a previously viable route reproducible across upgrades.
            loops=self.loop_ends()
            if loops:return self._search(src,ends,barriers,height,loops)
        ensure(winner is not None,'没有连通的街道路线')
        nodes=[winner]
        tags=[]
        while nodes[-1] in prev:
            parent,t=prev[nodes[-1]]
            tags.append(t)
            nodes.append(parent)
        nodes.reverse()
        tags.reverse()
        route=[[float(src[0]),float(src[1]),z,1]]
        for i,t in zip(nodes,[1]+tags):
            if t==-1:continue
            # Preserve short-pulse mode even when beginning mid-connector.
            if len(route)==1 and self.ranks[i]<0:t=3
            route.append([*self.p[i].tolist(),t])
        ensure(not any(blocked(a,b,walls) for a,b in zip(route,route[1:])),'街道路线穿过门栏或受阻记录')
        return route,winner


@lru_cache(maxsize=1)
def _load(path,stamp,digest,revision,npc_hash,gate_hash,fixture_hash=None,solid=frozenset()):
    if path.resolve()!=path or not 0<stamp[0]<=3*1024*1024:return
    with path.open('rb') as fp:raw=fp.read(3*1024*1024+1)
    if hashlib.sha256(raw).hexdigest()!=digest:return
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        if str(z['rev'])!=revision or str(z['npc'])!=npc_hash or str(z['gate'])!=gate_hash:return
        return Streets(z['points'],z['edges'],z['ranks'],fixtures=obstacles() if fixture_hash else (),solid=solid)


def network():
    import city_clearance
    path=st.BASE/FILE
    try:
        s=path.stat()
        data=_load(path,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),DIGEST,st.REV,npc._DIGEST,gates._INDEX,OBSTACLE_HASH if obstacles() else None,city_clearance.links())
    except (OSError,ValueError,KeyError,RuntimeError):data=None
    ensure(data and npc.index() is not None and gates.index(),'缺少匹配的街道、NPC 或电门数据')
    return data


ENTRY='city-access-v1.npz'
ENTRY_HASH='7a5cc9c3d190a061b831661689727f5c87ca77351b5ceafa416184c27cb2297d'


@lru_cache(maxsize=1)
def _entry(path,key,a,revision,digest,expected):
    if path.resolve()!=path or not 0<key[0]<32768:return
    with path.open('rb') as fp:raw=fp.read(32769)
    if hashlib.sha256(raw).hexdigest()!=expected:return
    with np.load(BytesIO(raw),allow_pickle=False) as d:
        if str(d['rev'])!=revision or int(d['instance'])!=a.instance or str(d['chart'])!=digest:return
        h,plant=d['walkable'],d['flora']
        if h.shape!=a.h.shape or plant.shape!=h.shape:return
        # Keep both carrying and sight-line masks isolated from this pedestrian-only map.
        blank=np.zeros_like(a.feet)
        return gc.Chart(h,blank,blank,plant,a.origin,a.c,a.instance,a.pitch)


def entrance(data):
    a=gc.chart(data)
    ensure(a is not None and data.get('scout'),'没有目的地局部地形')
    try:
        p=st.BASE/ENTRY
        s=p.stat()
        surface=_entry(p,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),a,st.REV,gc.DIGEST,ENTRY_HASH)
    except (OSError,ValueError,RuntimeError,KeyError):surface=None
    ensure(surface is not None,'缺少与搬运地形匹配的街道入口')
    return surface


def local(data,walls):
    a=entrance(data)
    valid=a.feet.copy()
    for w in walls:
        valid&=~a.spot((w['x'],w['y']),w.get('radius',11)+a.pitch)
    valid&=~a.spot(data['points']['pedestal'],3.3)
    valid&=~a.spot(data['points']['core'],4.5)
    safe=cv2.distanceTransform(valid.astype(np.uint8),cv2.DIST_L2,5)>1.45
    return a,valid,safe


def join(a,safe,p,goal,z=None):
    u=lane.cell(a,*p[:2])
    if not lane.inside(a,u) or not safe[u]:return []
    if z is not None and abs(32260+int(a.h[u])/100-z)>36:return []
    start=np.zeros_like(safe)
    start[u]=True
    finish=a.spot(goal,.48)&(abs(32260+a.h.astype(float)/100-goal[2])<=18)
    path=gc.connect(a.h,safe,start,finish,a.flora,limit=5400)
    return [[float(a.x[q]),float(a.y[q]),32260+int(a.h[q])/100,4] for q in path]


def approach(road,a,safe,goal):
    # The follower looks seven pixels ahead. Switch only where the *incoming*
    # segment already has that much overlap with the measured pedestrian surface.
    overlap=0.
    for i,(x,y,z,kind) in enumerate(road):
        if math.dist((x,y),goal[:2])>60:
            overlap=0.
            continue
        if i:
            u,v,h,_=road[i-1]
            overlap=(overlap+math.hypot(x-u,y-v) if lane.clear(a,safe,u,v,x,y) else 0.)
        if i and overlap<8.:continue
        path=join(a,safe,(x,y),goal,z)
        if path:return road[:i+1]+path
    raise Stop('进入电网前没有足够的连续可站立地形')


def plan(f,data,barriers,*,height=None,legacy=False):
    a,valid,safe=local(data,barriers)
    goal=data['scout'][0]
    src=f.x,f.y
    if math.dist(src,goal[:2])<=22:
        last=join(a,safe,src,goal,height)
        if last:return [[*src,last[0][2],4]]+last
    graph=network()
    ends={}
    for i,d in graph.anchors(goal,26):
        if len(ends)>=8:break
        path=join(a,safe,graph.p[i],goal,graph.p[i,2])
        if not path:continue
        ends[i]=len(path)*a.pitch*1.3
    if barriers and height is not None:
        # A stall adds one new circle. Rebuild the approach without that circle,
        # then replace its blocked prefix only if there is supported ground.
        import city_bypass
        found=city_bypass.deviation(graph,src,ends,barriers,height,legacy=legacy)
        if found:
            try:return approach(found[0],a,safe,goal)
            except Stop:pass
    road,_=graph.find(src,ends,barriers,height=height)
    return approach(road,a,safe,goal)


GROUND='city-ground-v1.npz'
GROUND_HASH='e86d9ab2beafb3f664ac69ea281988e6d205bf4bc13271faa70963fdadb1bdd6'


@lru_cache(maxsize=5)
def _surface_index(path,key,digest,network,entry,rev):
    if path.resolve()!=path or not 0<key[0]<65536:return {}
    with path.open('rb') as fp:raw=fp.read(65537)
    if hashlib.sha256(raw).hexdigest()!=digest:return {}
    with np.load(BytesIO(raw),allow_pickle=False) as db:
        if str(db['rev'])!=rev or str(db['network'])!=network or str(db['entry'])!=entry:return {}
        return {tuple(row[:6]):row[6:] for row in db['rows']}


def coverage(line):
    # Report only exact directed segments sampled offline. Neither NPC movement
    # nor a nearby sidewalk outline constitutes collision evidence for a player.
    try:
        p=st.BASE/GROUND
        s=p.stat()
        known=_surface_index(p,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),GROUND_HASH,DIGEST,ENTRY_HASH,st.REV)
    except (OSError,ValueError,KeyError,RuntimeError):known={}
    values=np.zeros(5)
    missing=0.
    for a,b in zip(line,line[1:]):
        row=known.get((*a[:3],*b[:3]))
        if row is None:missing+=math.dist(a[:2],b[:2])
        else:values+=row
    return dict(zip(('supported','bounds_only','edge','height_mismatch','unknown','unsampled'),
                    (round(float(v),2) for v in (*values,missing))))


def summary(line):
    lengths=[math.dist(a[:2],b[:2]) for a,b in zip(line,line[1:])]
    risky=sum(length for length,q in zip(lengths,line[1:]) if q[3]==3)
    stairs=[(d,max(q[3],t[3])) for d,q,t in zip(lengths,line,line[1:]) if min(q[3],t[3])>=7]
    return dict(distance=round(sum(lengths),2),nodes=len(line),
                stairs_px=round(sum(d for d,_ in stairs),2),
                stairs_probe_px=round(sum(d for d,k in stairs if k in (8,9)),2),
                local_bypass_px=round(sum(d for d,t in zip(lengths,line[1:]) if t[3]==5),2),street_transfers=sum(t[3]==1 for t in line[2:]),
                connectors=sum(t[3] in (2,3) and q[3] not in (2,3) for q,t in zip(line,line[1:])),
                ground_px=coverage(line),estimated_ground_px=round(risky,2),start=line[0][:2],end=line[-1][:2],
                height_range=[round(min(t[2] for t in line),1),round(max(t[2] for t in line),1)],
                verified=False,inputs=0)
