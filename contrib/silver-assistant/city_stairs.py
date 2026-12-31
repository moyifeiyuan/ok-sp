"""Versioned pedestrian links between street vertices and upper-floor chest charts."""
from functools import lru_cache
import hashlib,json,math
import numpy as np
import atlas_store as st
import city_routes as city
import grid_carry as gc
import grid_lane as lane
from growth import ensure

FILE='city-stairs-v1.json'
DIGEST='cf19e71ecd76c85e9c127954950698f504b8900bf85c2fd2392615c620845d73'
FLIGHT,PROBE,SILL=7,8,9


@lru_cache(maxsize=1)
def _read(path,stamp,digest,rev,network,charts):
    if path.resolve()!=path or not 0<stamp[0]<262144:return {}
    with path.open('rb') as stream:raw=stream.read(262144)
    if hashlib.sha256(raw).hexdigest()!=digest:return {}
    d=json.loads(raw)
    if (d['rev'],d['graph'],d['charts'])!=(rev,network,charts):return {}
    return d['stairs']


def links(charts):
    try:
        p=st.BASE/FILE
        s=p.stat()
        return _read(p,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),DIGEST,st.REV,city.DIGEST,charts)
    except (OSError,ValueError,KeyError,RuntimeError):return {}


def corridor(row,graph,chart,walls):
    anchor=row['anchor']
    points=row['points']
    ensure(0<=anchor<len(graph.p) and graph.ranks[anchor]>=0 and 36<=len(points)<=2000 and
           points[0][:3]==graph.p[anchor].tolist(),'楼梯起点与街道不匹配')
    ensure(all(q[3] in (FLIGHT,PROBE,SILL) for q in points) and
           all(0<math.dist(u[:2],v[:2])<.36 and
               abs(u[2]-v[2])<=(23 if u[3]==v[3]==SILL else 18)
               and not city.blocked(u,v,walls,margin=1.6) for u,v in zip(points,points[1:])),
           '楼梯高度异常或前方受阻')
    a,_,safe=chart.local(walls)
    # Leave enough measured floor on both sides of the controller handoff.
    overlap=0.
    for u,v in zip(points[-2::-1],points[::-1]):
        p=lane.cell(a,*u[:2])
        ensure(u[3]==v[3]==FLIGHT and lane.inside(a,p) and abs(chart.row(p,4)[2]-u[2])<18
               and lane.clear(a,safe,*u[:2],*v[:2]),'楼梯与上层站位不连续')
        overlap+=math.dist(u[:2],v[:2])
        if overlap>=8:break
    ensure(overlap>=8,'楼梯交接区域不足')
    tail=chart.trace(points[-1],safe)
    ensure(tail and abs(tail[0][2]-points[-1][2])<18,'楼梯与箱前不在同一层')
    return points,tail,a,safe


def enter(graph,start,height,barriers,walls,chart,row,*,detour=False):
    points,tail,_,_=corridor(row,graph,chart,walls)
    ends={row['anchor']:0.}
    import city_bypass
    found=city_bypass.deviation(graph,start,ends,barriers,height) if detour else None
    road,_=found or graph.find(start,ends,barriers,height=height)
    return road+points+tail


def leave(graph,f,walls,chart,row,exit_tag):
    points,tail,a,safe=corridor(row,graph,chart,walls)
    src=lane.cell(a,f.x,f.y)
    ensure(chart.near(f) and safe[src],'上层箱前位置不明')
    start=np.zeros_like(safe)
    goal=np.zeros_like(safe)
    start[src]=True
    goal[lane.cell(a,*tail[0][:2])]=True
    path=gc.connect(a.h,safe,start,goal,a.flora,limit=45000)
    ensure(path,'无法从上层箱前返回楼梯')
    return ([[f.x,f.y,chart.row(src,exit_tag)[2],exit_tag]]+
            [chart.row(q,exit_tag) for q in path]+points[::-1])
