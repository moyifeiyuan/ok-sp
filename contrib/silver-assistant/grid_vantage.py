"""Local walking to a supported view of an electric core. No grip, hook or chest inputs."""
import hashlib,math
from functools import lru_cache
from io import BytesIO
import cv2
import numpy as np
import atlas_store as st
import chest_run as ch
import collection
import grid_carry as gc
import grid_chain as chain
import grid_lane as lane
import grid_scout as scout
import hook_map
from client import Stop
from growth import ensure

FILE='grid-vantage-v1.npz'
DIGEST='ba7f7373efd0681331fad9d25501206241b117d3220bd953e5b2b5124569eaaf'
LIMIT=38


@lru_cache(maxsize=1)
def _load(path,stamp,rev,index,links,digest):
    if path.resolve()!=path or not 0<stamp[0]<=64000:return {}
    with path.open('rb') as stream:raw=stream.read(64001)
    if hashlib.sha256(raw).hexdigest()!=digest:return {}
    with np.load(BytesIO(raw),allow_pickle=False) as db:
        if (str(db['rev']),str(db['scout']),str(db['links']))!=(rev,index,links):return {}
        if str(db['hooks'])!=hook_map._SHA:return {}
        return {name[:-1]:(db[name],db[name[:-1]+'v'],db[name[:-1]+'p']) for name in db.files
                if name.startswith('SP') and name.endswith('h')}


def area(data):
    if not data or data.get('scout'):return
    try:
        p=st.BASE/FILE
        s=p.stat()
        entry=_load(p,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),st.REV,scout._INDEX,chain.DIGEST,DIGEST).get(data['id'])
        if not entry:return
        h,goals,q=entry
        if (h.shape!=(115,115) or h.dtype!=np.int16 or goals.shape!=h.shape or goals.dtype!=bool
                or q.shape!=(5,) or q[:4].tolist()!=[*data['points']['core'],data['instance']]
                or not .5119<q[4]<.5121):return
        return Surface(h,goals,q)
    except (OSError,RuntimeError,KeyError,TypeError,ValueError):return


class Surface:
    def __init__(self,h,goals,q):
        self.h=h.astype(np.int32)*2  # convert 1/50 height units to the lane solver's 1/100
        self.goals=goals
        self.origin=tuple(map(float,q[:2]))
        self.z0=float(q[2])-265.
        self.pitch=float(q[4])
        self.c=h.shape[0]//2
        x,y=np.indices(h.shape)
        self.x=self.origin[0]+(x-self.c)*self.pitch
        self.y=self.origin[1]+(y-self.c)*self.pitch
        self.heading=np.degrees(np.arctan2(self.origin[0]-self.x,self.y-self.origin[1]))

    def height(self,p):
        return self.z0+int(self.h[p])/100

    def point(self,p):
        return [round(float(self.x[p]),4),round(float(self.y[p]),4),round(self.height(p),2)]

    def mask(self,walls):
        valid=self.h>=0
        for w in walls:
            valid&=(self.x-w['x'])**2+(self.y-w['y'])**2>(w.get('radius',11)+self.pitch)**2
        return valid

    def position(self,f,valid):
        p=lane.cell(self,f.x,f.y)
        ensure(lane.inside(self,p) and valid[p],'不在核心附近有支撑的地面，未移动')
        return p

    def route(self,f,walls,misses=(),*,aligned=True):
        valid=self.mask(walls)
        p=self.position(f,valid)
        safe=cv2.distanceTransform(valid.astype('uint8'),cv2.DIST_L2,5)>1.4
        targets=self.goals&safe
        if aligned:targets&=np.abs((self.heading-f.angle+180)%360-180)<=15
        for x,y in misses:targets&=(self.x-x)**2+(self.y-y)**2>1.8**2
        # A cell boundary can be closer than the shortest keyboard pulse.
        # Allow a stationary visual check only across clear, supported ground.
        if safe[p] and not targets[p]:
            nearby=targets&((self.x-f.x)**2+(self.y-f.y)**2<=.44**2)
            if any(lane.clear(self,safe,f.x,f.y,self.x[u,v],self.y[u,v]) for u,v in np.argwhere(nearby)):
                return [p],valid,safe,targets
        start=np.zeros_like(valid)
        start[p]=True
        path=gc.connect(self.h,safe|start,start,targets,np.zeros_like(valid),limit=5600)
        ensure(path and len(path)<=84,'没有与当前层高、障碍和朝向匹配的核心观察通路')
        return path,valid,safe,targets

    def step(self,f,plan):
        path,valid,safe,targets=plan
        if len(path)==1:return
        pts=[self.point(p)[:2] for p in path[:11]]
        goal=pts[min(5,len(pts)-1)]
        best=None
        for n,key in enumerate(scout.KEYS):
            u,v=lane.direction(f.angle+n*45)
            for sec in (.04,.055,.075,.095,.12,.15):
                def at(speed):return f.x+u*speed*sec,f.y+v*speed*sec
                q,far=at(16),at(21)
                gain=math.dist(goal,(f.x,f.y))-math.dist(goal,q)
                in_view=targets[lane.cell(self,*q)] if lane.inside(self,lane.cell(self,*q)) else False
                if gain<.055 and not in_view:continue
                cell=lane.cell(self,*far)
                if not lane.inside(self,cell) or not safe[cell]:continue
                if not all(lane.clear(self,valid,f.x-r*v,f.y+r*u,far[0]-r*v,far[1]+r*u)
                           for r in (-.28,0,.28)):continue
                drift=max(min(math.dist(pos,b) for b in pts) for pos in (at(8),q,far))
                if drift>1.25:continue
                score=gain-.45*drift-.3*math.dist(goal,far)+.4*in_view
                if len(path)<7:
                    for speed in (11,13,15,17,19):
                        sample=lane.cell(self,*at(speed))
                        if lane.inside(self,sample) and targets[sample]:score+=.2
                if best is None or score>best[0]:best=score,key,sec
        ensure(best,'到观察点的短步没有足够余量')
        return best[1:]


def hooks(a,walls):
    rows=[]
    for key,kind,aim,land in hook_map.index():
        if math.dist(land[:2],a.origin)>28:continue
        f=ch.point(*land[:2])
        try:path,*_=a.route(f,walls,aligned=False)
        except Stop:continue
        if abs(a.height(path[0])-land[2])>36:continue
        rows.append(dict(setup=key,landing=list(land),ground_nodes=len(path),
                         facing=round(float(a.heading[path[-1]]),1),verified=False,inputs=0))
    return rows


def brief(a):
    return dict(views=int(a.goals.sum()),support=int((a.h>=0).sum()),local_only=True,
                can_grip=False,verified=False,inputs=0)


def preview(data):
    a=area(data)
    if not a:return
    walls=ch.paths.failed()
    result=dict(brief(a),landings=hooks(a,walls),path=[])
    last=collection.load('上次定位')
    if not all(type(last.get(k)) in (int,float) and math.isfinite(last[k]) for k in ('x','y','angle')):
        result['blocked_reason']='缺少已知位置或镜头朝向'
        return result
    from atlas_cv import Fix
    f=Fix(last['x'],last['y'],last['angle'],1.36,20,.2)
    try:route,*_=a.route(f,walls)
    except Stop as exc:
        result['blocked_reason']=str(exc)
        try:alt,*_=a.route(f,walls,aligned=False)
        except Stop:pass
        else:result['required_heading_deg']=round(float(a.heading[alt[-1]]),1)
    else:result['path']=[a.point(p) for p in route]
    return result


def check(at,m,*,reserved=None):
    import grid_catch
    pair=chain.binding(at,m)
    ensure(pair and area(pair[1]) is not None,'缺少对应电网的核心视点地形')
    box,data,_=pair
    done=st.progress()
    ensure(all(done.get(t) not in (*scout.PENDING,'受阻') for t in (m.id,box.id))
           and box.id not in collection.load('开箱记录') and grid_catch.saved(m,data)==reserved,
           '机关或宝箱已处理、受阻或已有抓取记录')
    return data


def reading(c,m,a,data,profile,scale):
    import grid_core,grid_grip,prism_task
    im=c.grab().copy()
    f=grid_grip.fix(im)
    ensure(f.count>=16 and 0<=f.error<.8 and 1.3<f.scale<1.44
           and all(math.isfinite(v) for v in (f.x,f.y,f.angle))
           and not prism_task.visible(im,profile),'定位质量不足或正在持物')
    p=a.position(f,a.h>=0)
    meters=grid_core.meters(im,scale)
    z=data['points']['chest_frame'][2]
    expect=math.hypot(f.distance(m)/2.56,(a.height(p)-z)/100)
    ensure(type(meters) is int and 0<=meters<=45 and abs(meters-expect)<=2.25,
           '电网任务距离与候选楼层不符')
    return im,f,meters,p


def observe(c,m,a,data,profile):
    import grid_grip
    first=reading(c,m,a,data,profile,1.55)
    c.hold(.18)
    frames=(first,reading(c,m,a,data,profile,2.5))
    (x,f,n,u),(y,g,k,v)=frames
    ensure(n==k and f.distance(g)<.52 and grid_grip.stable(x,y,f,g) and
           abs(a.height(u)-a.height(v))<=18,'核心观察点位置或任务画面不稳定')
    return g,n,(x,y)


def confirmed(f,frames,data):
    import grid_core
    core=data['points']['core']
    if not (5<=scout._distance(f,core)<=10 and lane.delta(scout.heading(f,core),f.angle)<20):return False
    hits=[grid_core.detect(a) for a in frames]
    return bool(all(hits) and math.dist(*hits)<=16 and all(abs(x-960)<390 for x,y in hits))


def complete(d):
    import city_travel
    row=d.copy()
    checksum=row.pop('checksum',None)
    try:
        if city_travel.digest(row)!=checksum:return False
    except (TypeError,ValueError):return False
    return (d.get('vantage')==DIGEST and d.get('revision')==st.REV and d.get('detected') is True
            and d.get('phase')=='已看到核心' and d.get('confirmed_frames')==2
            and not d.get('grab') and not d.get('carry') and d.get('solved') is False and d.get('collected') is False)

def run(c,at,m,ticket,*,transfer=None,guard=None,pickup=False):
    import prism_task,field_runner,city_travel
    data=check(at,m)
    a=area(data)
    if pickup:
        import grid_pickup
        ensure(transfer and guard,'缺少高台试抓任务')
        a=grid_pickup.deck(data)
        ref=grid_pickup.grip.references()
    profile=prism_task.profile()
    ensure(field_runner.profile().is_file(),'缺少跑图角色标定')
    path=st.WORLD/('观察核心-'+m.id+'.json')
    ensure(path.resolve()==path,'核心观察记录路径异常')
    prior=collection.load(path.stem)
    source=transfer.get('source') if transfer else None
    if transfer:
        ensure(guard and source and transfer['phase']=='登台','未确认钩索转场')
        guard()
    elif m.id=='SP2306':
        import grid_hook
        ensure(grid_hook.saved().get('phase') not in ('街道','入口',grid_hook.ISSUED,'登台'),
               '已有电网钩索断点，请沿用跨区钩索选项')
    stationary=bool(transfer and prior.get('hook_source')==source and
                    prior.get('phase') in ('更换观察点','角色复核','待核实视角','已看到核心'))
    if stationary or prior.get('phase')=='短步前':
        d=prior.copy()
        checksum=d.pop('checksum',None)
        ensure(city_travel.digest(d)==checksum and d.get('id')==m.id and d.get('vantage')==DIGEST
               and d.get('revision')==st.REV and d.get('index')==scout._INDEX and d.get('hook_source')==source
               and city_travel.point(d.get('position')) and city_travel.number(d.get('seconds'))
               and ((stationary and d['seconds']==0) or
                    (.04<=d['seconds']<=.15 and city_travel.number(d.get('direction'))))
               and type(d.get('steps')) is int and int(not stationary)<=d['steps']<=LIMIT
               and type(d.get('stalls')) is int and 0<=d['stalls']<2
               and d.get('solved') is False and d.get('collected') is False
               and not any(d.get(k) for k in ('grab','carry'))
               and (not d.get('detected') or (stationary and complete(prior)))
               and type(d.get('missed')) is list and len(d['missed'])<=2
               and all(map(city_travel.point,d['missed'])),'核心观察路线断点不匹配')
        if stationary:
            d.pop('detected',None)
            d.pop('confirmed_frames',None)
            if d['phase']=='待核实视角':d['missed']=[]
        d.update(ticket=ticket,resumed=True)
    else:
        d=dict(id=m.id,ticket=ticket,index=scout._INDEX,vantage=DIGEST,revision=st.REV,
               phase='定位',steps=0,missed=[],stalls=0,seconds=0.,solved=False,collected=False)
    if transfer:d.update(hook_source=source,hook_setup=transfer['setup'])
    if pickup:d.update(pickup_deck=grid_pickup.DIGEST)
    def save(phase):
        d['phase']=phase
        st.write_json(path,dict(d,checksum=city_travel.digest(d)))
    c.begin()
    switched=False
    while True:
        if guard:guard()
        ensure(check(at,m)==data,'核心目标变化')
        f,meters,frames=observe(c,m,a,data,profile)
        if stationary:
            ensure(math.dist((f.x,f.y),d['position'])<.85,'离开登台后的观察位置，停止复核')
            stationary=False
        if transfer and not d['steps']:
            ensure(math.dist((f.x,f.y),transfer['landing'])<1,'位置已离开核实后的钩索落点')
        if d['seconds']:
            x,y=f.x-d['position'][0],f.y-d['position'][1]
            dx,dy=lane.direction(d['direction'])
            advance=x*dx+y*dy
            ensure(-.35<=advance<=21*d['seconds']+.78 and abs(x*dy-y*dx)<.86,
                   '离开核心观察断点，禁止重放上步')
            d['stalls']=d['stalls']+1 if advance<.24 else 0
            d['seconds']=0.
        d.update(position=[f.x,f.y],meters=meters,angle=f.angle)
        if d['stalls']>=2 or d['steps']>=LIMIT:
            save('位移异常')
            raise Stop('核心观察连续受阻或步数用尽')
        walls=ch.paths.failed()
        if pickup:grid_pickup.focus(a,f)
        try:plan=a.route(f,walls,d['missed'])
        except Stop:
            if not d['missed']:raise
            save('待核实视角')
            return m.id+' 无其他可用观察点，未交互'
        if field_runner.ready(c):
            ensure(not switched,'跑图角色反复切换')
            switched=True
            save('角色复核')
            continue
        if len(plan[0])==1:
            if pickup:
                found=grid_pickup.clear(a,f,walls) and grid_pickup.centered(frames,ref)
            else:found=confirmed(f,frames,data)
            if found:
                d.update(detected=True,confirmed_frames=2)
                save('已看到核心')
                return m.id+' 连续两帧看到核心，停在观察点，未抓取或开箱'
            if pickup or len(d['missed'])>=2:
                save('待核实视角')
                return m.id+' 观察点未连续确认核心，未交互'
            d['missed'].append([f.x,f.y])
            save('更换观察点')
            continue
        key,sec=a.step(f,plan)
        ensure(check(at,m)==data and ch.paths.failed()==walls,'核心路线状态变化')
        d.update(steps=d['steps']+1,seconds=sec,direction=f.angle+45*scout.KEYS.index(key))
        save('短步前')
        import grid_grip
        im,g,k,p=reading(c,m,a,data,profile,1.55)
        ensure(k==meters and grid_grip.stable(frames[-1],im,f,g) and f.distance(g)<.35
               and abs(a.height(plan[0][0])-a.height(p))<=18,'短步前位置、方向或任务发生变化')
        u,v=lane.direction(g.angle+45*scout.KEYS.index(key))
        x,y=g.x+21*sec*u,g.y+21*sec*v
        end=lane.cell(a,x,y)
        ensure(lane.inside(a,end) and plan[2][end]
               and all(lane.clear(a,plan[1],g.x-r*v,g.y+r*u,x-r*v,y+r*u) for r in (-.28,0,.28)),
               '短步前地面余量不足')
        if guard:guard()
        c.walk(key,sec)
        c.hold(.55)
