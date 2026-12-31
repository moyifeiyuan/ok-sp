"""Use the surveyed stairs in reverse and rejoin the street from a fresh fix."""
import math
import chest_routes as rt

# Never move by elapsed time alone. Each bend is checked against the minimap.
DESCENT=((4594,600),(4593,574),(4588,551),(4583,539),(4581,527),
         (4576,519),(4569,512),(4548,514),(4542,488),(4545,455))
# This is the lower road under the overpass. The apparent north-south
# crossing on the overhead map is one floor higher than the player.
STREET=((4591,455),(4637,455),(4683,455),(4728,458),(4774,458),
        (4820,458),(4866,458),(4909,453),(4947,440),(4994,440),
        (5040,440),(5077,465),(5077,499),(5078,530),(5091,538),
        (5093,549),(5093,564),(5091,578),(5111,579),(5125,578),
        (5125,604),(5117,634),(5097,646),(5096,687),(5095,728),(5050,742),
        (5006,741),)+rt.PARK_GATE
PATH=DESCENT+STREET
GARDEN=('MT1103010','MT1103011')


# Each earned leg covers a bounded piece of the lower road. No extra
# steps for elapsed time, repeated visits or targets outside the corridor.
MILESTONES=((4774,458),(5040,440),(5125,604),(5095,728),(4974,748))


def credit(report,f,goal):
    if not (report.get('transit') and report.get('street_reached')):return
    level=report.get('road_stage',0)
    if type(level)!=int or not 0<=level<len(MILESTONES):return
    if rt.xy(goal)==MILESTONES[level] and f.distance(goal)<=9:
        report['road_stage']=level+1


def available(at,m):
    ref=at.db.get('SP2439')
    return bool(ref and ref.dist(4560,559)<=4 and m.item=='material' and
                4810<=m.x<=4960 and 785<=m.y<=920 and not m.uncertain)


def landing(point):
    return ((5070<=point.x<=5130 and 525<=point.y<=640) or
            (4910<=point.x<=4975 and 745<=point.y<=845))


def continuation(f):
    # Project onto the nearest segment, never backtrack to a passed corner.
    candidates=[]
    for i,((x,y),(u,v)) in enumerate(zip(PATH,PATH[1:])):
        dx,dy=u-x,v-y
        t=min(1.,max(0.,((f.x-x)*dx+(f.y-y)*dy)/(dx*dx+dy*dy)))
        err=math.hypot(f.x-x-t*dx,f.y-y-t*dy)
        street=455<=f.y<=486 and 4695<=f.x<=5070 and y<=468 and x>=4650
        if err>(14 if i<7 else 29 if street else 17):continue
        offset=i+1
        if math.hypot(f.x-u,f.y-v)<=(3.5 if offset<len(DESCENT) or landing(rt.node(u,v)) else 9):offset+=1
        candidates.append((err,-offset))
    if candidates:return -min(candidates)[1]
    if 4558<=f.x<=4617 and 560<=f.y<=624:
        return 0 if f.y>=588 else 1
    return None


def park(at,f,m):
    # Stay on the pavement until the break in the fence north of the fountain.
    if not available(at,m) or not (4830<=f.x<=5065 and 717<=f.y<=780):return []
    if at.db.get('SP2446') is None or at.db['SP2446'].dist(5017,841)>4:return []
    xs=[4860,4898,4934,4974] if f.x<4974 else [5034,5001,4974]
    pts=[rt.node(x,748) for x in xs if x==4974 or (f.x<4974 and x>f.x+6) or (f.x>=4974 and x<f.x-6)]
    if f.y>759:pts.insert(0,rt.node(f.x,747))
    pts.extend(rt.node(*p) for p in rt.PARK_GATE[1:])
    if rt.obstructed(f,pts,rt.failed()) or any(a.distance(b)>52 for a,b in zip([f]+pts,pts)):return []
    return pts


def path(at,f,m):
    if not available(at,m):return []
    # The shop entrance projects over the road on the 2-D map. Retrace
    # the low steps to the west first instead of pushing into the side wall.
    if 4938<=f.x<=4983 and 467<=f.y<=489:
        index=PATH.index((4947,440))
        pts=[rt.node(4950,478)] if f.x>4955 else []
        pts.extend(rt.node(*p) for p in PATH[index:])
    else:
        index=continuation(f)
        if index is None or index>=len(PATH):return []
        pts=[rt.node(*p) for p in PATH[index:]]
    if f.distance(pts[0])>55 and index>0:pts.insert(0,rt.node(*PATH[index-1]))
    if any(p.distance(q)>55 for p,q in zip([f]+pts,pts)):return []
    blocks=rt.failed()
    for i,(p,q) in enumerate(zip([f]+pts,pts),index):
        for b in blocks:
            # These projections came from the planter below the surveyed
            # stair, not its walkable upper landing. Never ignore encounters.
            if (2<=i<=7 and b.get('kind')!='fight' and b.get('id') in GARDEN
                    and 4560<=b['x']<=4590 and 508<=b['y']<=534):continue
            if rt.crosses(b,p,q):return []
    return pts


def resumable(at,f,m,prior,ticket):
    if (prior.get('phase')!='寻路' or prior.get('target')!=m.id or not ticket or
            prior.get('ticket')!=ticket or not prior.get('transit') or
            f.distance(m)>535 or not available(at,m)):return False
    for key in ('start','last'):
        p=prior.get(key)
        if not isinstance(p,list) or len(p)!=2 or not all(type(v) in (float,int) and math.isfinite(v) for v in p):
            return False
    return (m.dist(*prior['start'])<=420 and math.dist(rt.xy(f),prior['last'])<24
            and bool(path(at,f,m)))
