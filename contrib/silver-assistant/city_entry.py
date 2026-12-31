"""Street approach to a surveyed activity. Persist inside the owning job only."""
from copy import deepcopy
import math
import atlas_store as st
import city_travel as ct
import city_routes as city
import city_bypass as bypass
import chest_run as ch
import collection
from growth import ensure

# (reference, NPC node, projected position and elevation, activity start)
PARK='park'
RIVER='river'
GATES={
    'hook2228':('SP2054',44133,(3270.83325,3428.33691,33433.07422),(3270.83325,3428.33691)),
    'hook10120':('SP2306',67025,(2430.43994,2314.42334,32838.2539),(2430.43994,2314.42334)),
    PARK:('SP2446',25793,(4912.105,768.594,32115.10),(4912.105,768.594)),
    RIVER:('SP3817',66413,(3855.474,468.064,31396.91),(3855.,454.)),
}


FILE='activity-ground-v1.npz'
GROUND_HASH='b87574c9a7282fc715de84aa9a6d09d33a98fbbc2703e0137d9565942bceb62a'


HOOK_FILE='hook-projected-v1.npz'
HOOK_HASH='e35f9dd59bdc3e4a55cb291f590fa4bfeda531b02de3d55410df14fda404ece6'


ROOF_FILE='roof-data-v1.npz'
ROOF_HASH='0b1cfdc04187b1af1dd7b83c8a44bd3247c7b91ab390ced1e282bc3b33a31aa4'


def pavement(kind):
    if kind=='hook2228':return ROOF_FILE,ROOF_HASH
    if kind=='hook10120':return HOOK_FILE,HOOK_HASH
    return FILE,GROUND_HASH


def surfaces(kind=None):
    name,expected=pavement(kind)
    p=st.BASE/name
    try:
        stat=p.stat()
        return city._surface_index(p,(stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns),
                                   expected,city.DIGEST,city.ENTRY_HASH,st.REV)
    except (OSError,ValueError,KeyError,RuntimeError):return {}


def classify(line,*,apply=False,kind=None):
    known=surfaces(kind) if kind in ('hook10120','hook2228') else surfaces()
    if kind in ('hook10120','hook2228'):ensure(known,'缺少匹配的钩索入口路面资料')
    if kind=='hook2228':ensure(city.obstacles(),'缺少对应版本的街道障碍数据')
    totals=[0.]*6
    unsampled=slow=0.
    for a,b in zip(line,line[1:]):
        row=known.get((*a[:3],*b[:3]))
        length=math.dist(a[:2],b[:2])
        if row is None:
            unsampled+=length
            probe=True
        else:
            ensure(len(row)==6 and row[5]==0,'街道落脚点被占用')
            totals=[v+float(t) for v,t in zip(totals,row)]
            probe=any(row[2:5]) or (kind=='hook2228' and row[1]>0)
        # 3 is the pilot's short-pulse mode for uncertain street joins.
        if probe and apply and b[3]!=bypass.TAG:b[3]=3
        if probe or b[3]==3:slow+=length
    fields=('supported','bounds_only','edge','height_mismatch','unknown','occupied','unsampled')
    return dict(zip(fields,[round(v,2) for v in (*totals,unsampled)])),round(slow,2)


def plan(f,data,walls,*,height=None,local=True):
    ref,node,anchor,goal=GATES[data['gateway']]
    graph=city.network()
    ensure(node<len(graph.p) and math.dist(graph.p[node],anchor)<.1,'街道入口坐标或层高变化')
    start=f.x,f.y
    ends={node:0.}
    line=None
    if walls and height is not None and local:
        # Recreate the street before the latest stall. An obstacle may
        # disconnect an entire NPC lane even on a wide, flat pavement.
        from client import Stop
        found=bypass.deviation(graph,start,ends,walls,height)
        if found:
            try:
                classify(found[0],kind=data['gateway'])
                line=found[0]
            except Stop:pass
    if line is None:line,_=graph.find(start,ends,walls,height=height)
    if math.dist(line[-1][:2],goal)>.1:
        # No measured pavement on the final crossing. Treat as a short,
        # low-speed trial, never as a verified continuation of the NPC track.
        ensure(math.dist(line[-1][:2],goal)<=15 and not city.blocked(line[-1],goal,city.panels()+walls),
               '路口与巡猎起点之间受阻')
        line.append([*goal,anchor[2],3])
    classify(line,apply=True,kind=data['gateway'])
    return line


def previous():
    pos=collection.load('上次定位')
    ensure(ct.point([pos.get('x'),pos.get('y')]),'缺少上次定位，先读取位置')
    return ch.point(pos['x'],pos['y'])


class Journey:
    def __init__(self,at,kind,parent,context):
        self.kind=kind
        self.parent=parent
        ref,_,_,self.goal=GATES[kind]
        self.m=at.db.get(ref)
        ensure(self.m is not None,'缺少跨区入口参照点')
        self.data=dict(gateway=kind,instance=[kind,GATES[kind],context,pavement(kind)[1]])
        self.persist=None

    def read(self):
        if 'street_leg' not in self.parent:return {}
        d=ct.validate_record(self.parent['street_leg'],self.m,self.data)
        ensure(d.get('phase')=='detour' or type(d.get('route')) is str,'跨区断点缺少路线')
        return deepcopy(d)

    def save(self,m,d):
        self.parent['street_leg']=dict(deepcopy(d),checksum=ct.digest(d))
        self.persist()

    def arrived(self,f,g):
        ensure(f.distance(g)<.85 and math.dist((g.x,g.y),self.goal)<=1.5,'街道入口未站稳')

    def preview(self,f):
        d=self.read()
        if d.get('phase')=='arrival':
            self.arrived(ch.point(*d['last']),f)
            return dict(phase='arrival',steps=d['steps'],verified=False,inputs=0)
        d,line,track=ct.start(f,self.m,self.data,d)
        turn=d.get('yaw',{})
        track.locate(ch.point(*d['last']) if turn.get('phase')=='turn' else f)
        summary=city.summary(line)
        if self.kind in ('hook10120','hook2228'):
            import street_yaw
            summary['yaw']=dict(position=list(street_yaw.CENTER),target=street_yaw.TARGETS[self.kind],
                                phase=turn.get('phase','planned'),pulses=turn.get('pulses',0),
                                on_route=street_yaw.on_route(track))
        summary['ground_px'],summary['slow_px']=classify(line,kind=self.kind)
        summary['static_obstacles']=len(city.obstacles())
        summary.update(ct.collision_summary(track))
        # After retagging, tag counts describe slow sections rather than
        # physical transfers. Do not report them as topology measurements.
        for key in ('connectors','street_transfers','estimated_ground_px'):summary.pop(key)
        return dict(summary,remaining=round(float(track.arc[-1])-track.cursor,2),
                    phase='resume' if d['steps'] else 'street',steps=d['steps'],detours=d['detours'])

    def run(self,c,at,ticket,guard,persist):
        self.persist=persist
        guard()
        d=self.read()
        ensure(ct.field_runner.profile().is_file(),'跑图角色尚未标定')
        profile=ct.catch.prism.profile()
        ensure(not ct.catch.prism.visible(c.grab(),profile),'已在持物，禁止跨区')
        f=ct.fix(c,None)
        if d.get('phase')=='arrival':
            self.arrived(ch.point(*d['last']),f)
            g=ct.fix(c,f)
            self.arrived(f,g)
        else:
            g=ct.drive(c,at,self.m,self.data,ticket,f,profile,guard=guard,journey=self)
        guard()
        ensure(not ct.catch.prism.visible(c.grab(),profile),'入口处检测到持物，未开始后续任务')
        return g

    def finish(self):
        d=self.read()
        ensure(d.get('phase')=='arrival','未核实抵达街道入口')
        self.parent['street_result']=dict(gateway=self.kind,steps=d['steps'],detours=d['detours'],last=d['last'])
        if d.get('yaw'):
            self.parent['street_result']['yaw']={k:d['yaw'][k] for k in ('initial','angle','pulses','steps','phase')}
        del self.parent['street_leg']
