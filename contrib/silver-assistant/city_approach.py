"""Optional ordinary-box approaches over partially known ground.

A thin ground-component bound and NPC elevation are evidence for a probe only.
They never constitute independent proof of floor, arrival, or a reward.
"""
import hashlib,heapq,math
from functools import lru_cache
from io import BytesIO

import numpy as np
import atlas_store as st
import grid_lane as lane
import city_routes as city
from growth import ensure

FILE='city-aprons-v1.npz'
DIGEST='0e67404b442ae4675f2a0387f1dafde9a585c1ac3749ccecf446a912104916de'


EXTRA='city-aprons-extra-v1.npz'
EXTRA_DIGEST='dc80c798f1009fa230e44cb134b2c757e306399141df6d9bb01cbe0f6054ca64'


@lru_cache(maxsize=2)
def _read(path,stamp,rev,graph,charts,digest,make):
    if path.resolve()!=path or not 0<stamp[0]<=2097152:return {}
    with path.open('rb') as stream:raw=stream.read(2097153)
    if hashlib.sha256(raw).hexdigest()!=digest:return {}
    result={}
    with np.load(BytesIO(raw),allow_pickle=False) as db:
        if (str(db['rev']),str(db['graph']),str(db['charts']))!=(rev,graph,charts):return {}
        fields=('keys','planes','origins','height','goal','cost','pred','observed')
        for k,plane,origin,h,goal,cost,pred,observed in zip(*(db[field] for field in fields),strict=True):
            chart=make(str(k),origin,h,goal,cost,pred)
            chart.plane=str(plane)
            chart.observed=observed
            result[chart.key]=chart
    return result


def load(charts,make):
    return _archive(charts,make,FILE,DIGEST)


def supplement(charts,make):
    return _archive(charts,make,EXTRA,EXTRA_DIGEST)


def _archive(charts,make,name,digest):
    try:
        p=st.BASE/name
        s=p.stat()
        return _read(p,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),st.REV,city.DIGEST,charts,digest,make)
    except (OSError,ValueError,KeyError,RuntimeError):return {}


def extend(chart,graph,safe,walls,edges,valid):
    # A final anchor can fall just short of the required overlap. Extend
    # along a measured NPC edge only, never beyond the next sample.
    result={}
    for i in valid:
        for j,d,kind in edges[i]:
            if kind or d<6.1 or d>=8.1:continue
            for n,_,e,t in graph.adj[j]:
                if n==i or t or e in graph.fixed_ban:continue
                u,v=graph.p[j],graph.p[n]
                length=math.dist(u[:2],v[:2])
                for span in (.5,1.,1.5,2.):
                    if span>=length:break
                    q=u+(v-u)*(span/length)
                    if abs(q[2]-u[2])>18 or city.blocked(u,q,walls,.5):break
                    if not lane.clear(chart.area,safe,*u[:2],*q[:2]):break
                    cell=lane.cell(chart.area,*q[:2])
                    if abs(chart.row(cell,4)[2]-q[2])>=21:break
                    if math.dist(graph.p[i,:2],q[:2])<8.1:continue
                    tail=chart.trace(q,safe)
                    if not tail or math.dist(graph.p[i,:2],tail[min(15,len(tail)-1)][:2])<7:continue
                    cost=d+span+float(chart.cost[cell])*chart.area.pitch
                    if i not in result or result[i][0]>cost:
                        result[i]=cost,[(j,0),(tuple(map(float,q)),0)]
    return result


def handoffs(chart,graph,walls):
    """Find a same-level approach of at least 8 px inside the chart.

    Choosing only the cheapest endpoint often stops at its edge. Search short,
    connected NPC segments first and include them in each candidate's cost.
    """
    a,_,safe=chart.local(walls)
    tails={i:chart.trace(graph.p[i],safe) for i in chart.entrances(graph)}
    valid={i:d for i,d in chart.entrances(graph).items() if tails[i]}
    edges={}
    for i in valid:
        edges[i]=[]
        for j,_,e,kind in graph.adj[i]:
            if j not in valid or kind>1 or e in graph.fixed_ban:continue
            u,v=graph.p[i],graph.p[j]
            if not lane.clear(a,safe,*u[:2],*v[:2]) or city.blocked(u,v,walls,.5):continue
            edges[i].append((j,math.dist(u[:2],v[:2]),int(kind)))
    result={}
    for i in valid:
        queue=[(0.,i,[])]
        seen=set()
        while queue:
            d,j,line=heapq.heappop(queue)
            if j in seen:continue
            seen.add(j)
            if math.dist(graph.p[i,:2],graph.p[j,:2])>=8.1:
                # Reject a turn that folds straight back onto our entrance.
                # Nearby opposing segments otherwise compete for the same fix.
                far=tails[j][min(15,len(tails[j])-1)][:2]
                if math.dist(far,graph.p[i,:2])<7:continue
                # Prefer continuing on one NPC trajectory over weaving back
                # across an adjacent lane in the last few metres.
                cost=d+valid[j]+8*sum(kind==1 for _,kind in line)
                if i not in result or result[i][0]>cost:result[i]=cost,line
                continue
            for q,s,kind in edges[j]:
                if q not in seen and d+s<20:heapq.heappush(queue,(d+s,q,line+[(q,kind)]))
    return (result or extend(chart,graph,safe,walls,edges,valid)),safe


def enter(chart,graph,start,height,barriers,walls,*,detour=False):
    links,safe=handoffs(chart,graph,walls)
    ensure(links,'试探路线没有同层街道交接段')
    ends={i:cost for i,(cost,_) in links.items()}
    import city_bypass
    found=city_bypass.deviation(graph,start,ends,barriers,height) if detour else None
    road,w=found or graph.find(start,ends,barriers,height=height)
    for i,kind in links[w][1]:
        point=i if isinstance(i,tuple) else graph.p[i].tolist()
        road.append([*point,kind])
    tail=chart.trace(road[-1],safe)
    ensure(tail,'试探路线与箱前地形不连通')
    ensure(all(lane.clear(chart.area,safe,*u[:2],*v[:2]) for u,v in zip(tail,tail[1:])),
           '试探路线经过受阻格或高差过大')
    return road+tail


def describe(line,source,target):
    total=estimated=0.
    for u,v in zip(line,line[1:]):
        chart=target if v[3]==4 else source if v[3]==6 else None
        if not chart or not chart.plane:continue
        length=math.dist(u[:2],v[:2])
        total+=length
        a=chart.area
        if not lane.clear(a,chart.observed,*u[:2],*v[:2]):estimated+=length
    return dict(local_trial_px=round(total,2),local_estimated_px=round(estimated,2))
