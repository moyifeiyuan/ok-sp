"""One optional, checkpointed electric-grid delivery. No manual drop, throw or chest key."""
import math
from copy import deepcopy
import grid_catch as catch
import grid_lane as lane
import grid_grip as grip
import grid_signal as signal
import grid_scout as scout
import prism_task as prism
import atlas_store as st
import chest_run as ch
from growth import ensure
from client import Stop
from vision import Page,words


def approach(data,f,blocks):
    """Finish on a cell that supports the pickup AND the first carried step."""
    plan=lane.Lane(data,blocks,f.angle).route()
    a=plan.a
    here=f.x,f.y
    p=lane.cell(a,*here)
    if lane.inside(a,p) and plan.start()[p] and scout._distance(f,data['scout'][-1])<=1.65:
        plan.route(here)
        ensure(plan.step(f),'搬运起点异常')
        return None
    q=plan.path[0]
    feet=a.feet.copy()
    for o in blocks:feet&=~a.spot((o['x'],o['y']),o.get('radius',11)+a.pitch)
    # Each keyboard pulse has a minimum duration. A single pulse can overshoot
    # even nearby cells, so score a second correction before taking the first.
    starts=plan.start()
    choices=[(key,sec,x,y) for j,key in enumerate(scout.KEYS)
             for x,y in [lane.direction(f.angle+j*45)] for sec in (.04,.05,.065,.08,.10,.125)]
    def score(origin,move):
        _,sec,x,y=move
        end=origin[0]+x*sec*21,origin[1]+y*sec*21
        land=origin[0]+x*sec*16,origin[1]+y*sec*16
        if math.dist(end,data['scout'][-1][:2])>2.10 or not lane.clear(a,feet,*origin,*end):return
        hits=0
        for speed in (14,15,16,17,18):
            sample=origin[0]+x*sec*speed,origin[1]+y*sec*speed
            if starts[lane.cell(a,*sample)] and math.dist(sample,data['scout'][-1][:2])<=1.63:hits+=1
        return hits,land
    candidates=[]
    for move in choices:
        result=score(here,move)
        if not result:continue
        hits,land=result
        if hits and starts[lane.cell(a,*land)] and math.dist(land,data['scout'][-1][:2])<=1.63:
            candidates.append((-hits,math.dist(land,q),*move[:2]))
        elif not candidates or min(candidates)[0]>=0:
            for follow in choices:
                after=score(land,follow)
                if after and after[0] and starts[lane.cell(a,*after[1])]:
                    candidates.append((5-after[0],math.dist(q,after[1])+.05*math.dist(q,land),*move[:2]))
    ensure(candidates,'抓取前无安全站位微调')
    return min(candidates)[2:]


def check_hold(frame,profile):
    return prism.visible(frame,profile) and grip.carried(frame)


def observe(c,m,data,box,profile):
    # A single occluded core or unreadable digit warrants one fresh pair without input.
    retried=False
    # Release of the core can precede the shield animation by several seconds.
    for i in range(5):
        if i:c.hold(.62)
        a=c.grab()
        c.hold(.18)
        b=c.grab()
        f,g=grip.fix(a),grip.fix(b)
        ensure(grip.stable(a,b,f,g) and f.distance(g)<.65,'搬运定位未稳定')
        held=[prism.visible(t,profile) for t in (a,b)]
        if all(held):
            meters=[]
            for frame,pose in ((a,f),(b,g)):
                page=Page(words(frame,(1640,903,1919,1070),1.0))
                ensure(prism.hold_controls(frame,page) and not ch.grid_departure(frame),
                       '未核实握持栏和电网区域')
                seen=grip.carried(frame)
                distance=grip.meters(frame) if seen else None
                if distance is None and not retried:
                    retried=True
                    break
                ensure(seen,'核心受遮挡或位置不符，保持原地')
                ensure(type(distance) is int,'未读到电网任务距离，保持原地')
                ensure(abs(pose.distance(m)/2.56-distance)<=4,
                       '电网任务与当前位置不符')
                meters.append(distance)
            if len(meters)!=2:continue
            ensure(meters[0]==meters[1],'电网任务距离变化')
            return 'holding',g
        if any(held):continue
        status=signal.inspect(a,b,f,g,data['points'],box)
        if status=='shield_absent':return status,g
        if status not in ('transition','barrier_active','unresolved'):break
    raise Stop('握持结束，尚未确认核心入座及屏障消失')


def run(c,at,m,d,data,profile,save):
    saved=catch.saved(m,data)
    ensure(saved and saved['phase']=='held' and saved.get('confirmed'),'未确认已握持')
    binding=catch.chain.binding(at,m)
    ensure(binding and binding[1]==data,'电网目标已变化')
    box=binding[0]
    route=last_failures=None
    pose=saved.get('pose')
    def numbers(v,n):
        return type(v) is list and len(v)==n and all(type(t) in (int,float) and math.isfinite(t) for t in v)
    ensure(numbers(pose,3) and math.dist(pose[:2],data['scout'][-1][:2])<=1.65,'无效的试抓位置')
    plan=deepcopy(saved.get('delivery'))
    if plan is None:
        plan=dict(chart=lane.gc.DIGEST,start=pose,angle=pose[2],steps=0,stalls=0,pauses=0,speed=6.,blocks=[],last=pose[:2])
    ensure(isinstance(plan,dict) and plan.get('chart')==lane.gc.DIGEST and plan.get('start')==pose
           and plan.get('angle')==pose[2] and numbers(plan.get('last'),2)
           and all(type(plan.get(k)) is int and 0<=plan[k]<=v for k,v in (('steps',85),('pauses',2),('stalls',1)))
           and numbers([plan.get('speed')],1) and 4<=plan['speed']<=8
           and type(plan.get('blocks')) is list and len(plan['blocks'])<=2
           and all(type(o) is dict and numbers([o.get('x'),o.get('y')],2) and o.get('radius')==1
                   for o in plan['blocks']),'搬运记录异常')
    pending=plan.get('action')
    ensure(pending is None or (type(pending) is list and len(pending)==2 and pending[0] in scout.KEYS
           and numbers(pending[1:],1) and .04<=pending[1]<=.59),'上次移动记录无效')
    d.update(source=saved['source'],carry=True,grab=True,gripped=True,recovered=saved['source']!=d['ticket'])
    def checkpoint(phase):
        nonlocal saved
        ensure(saved==catch.saved(m,data) and catch.check(at,m)==data,'搬运期间目标或记录变化')
        saved=dict(saved,delivery=deepcopy(plan))
        st.write_json(catch.pin(m),saved)
        d.update(carry_steps=plan['steps'],replans=len(plan['blocks']))
        save(phase)
    while True:
        save('搬运待核验')
        state,f=observe(c,m,data,box,profile)
        here=[f.x,f.y]
        d.update(position=here)
        moved=math.dist(plan['last'],here)
        action=plan.get('action')
        ensure(moved<=(action[1]*8.4+.9 if action else 1.0),'搬运中断后位置异常')
        if state=='shield_absent':
            ensure(plan['steps']>0 and scout._distance(f,data['points']['seated'])<=13,
                   '尚未沿本次路线送达底座')
            plan.update(last=here,action=None,delivered=True)
            d.update(confirmed_frames=2,delivered=True,signal=state,holding=False)
            checkpoint('已复核屏障解除')
            return m.id+' 已送达并双帧复核屏障解除，未开箱或记入收集'
        ensure(not plan.get('delivered'),'已完成送达复核却再次持物')
        if action:
            key,seconds=action
            x,y=lane.direction(plan['angle']+45*scout.KEYS.index(key))
            dx,dy=f.x-plan['last'][0],f.y-plan['last'][1]
            ensure(abs(dx*y-dy*x)<.9 and dx*x+dy*y>-.46,'搬运中发生横向偏移或反向移动')
            plan['stalls']=plan['stalls']+1 if moved<.24 else 0
            if moved>.35 and seconds>.13:
                plan['speed']=max(4.,min(8.,.6*plan['speed']+.4*moved/seconds))
            if plan['stalls']>=2:
                ensure(len(plan['blocks'])<2,'连续受阻，停止搬运')
                plan['blocks']=plan['blocks']+[dict(x=f.x+2.4*x,y=f.y+2.4*y,radius=1.)]
                plan['stalls']=0
                route=None
        plan.update(last=here,action=None)
        checkpoint('已复核持物位置')
        failures=ch.paths.failed()
        if route is None or failures!=last_failures:
            route=lane.Lane(data,failures+plan['blocks'],plan['angle']).route(here)
            last_failures=failures
        action=route.step(f,plan['speed'])
        if action is None:
            ensure(plan['pauses']<2,'底座附近未吸附，保留握持，禁止投掷')
            plan['pauses']+=1
            checkpoint('等待底座吸附')
            c.hold(.9)
            continue
        ensure(plan['steps']<85,'已达搬运步数上限')
        plan.update(steps=plan['steps']+1,action=list(action))
        checkpoint('搬运待核验')
        fresh=c.grab()
        fix=grip.fix(fresh)
        ensure(fix.distance(f)<.37 and lane.delta(fix.angle,f.angle)<1.1
               and check_hold(fresh,profile) and route.step(fix,plan['speed'],only=action)==action,
               '按键前握持、站位或安全方向变化')
        c._move(*action,lambda frame:check_hold(frame,profile),.07)
        c.hold(.62)
