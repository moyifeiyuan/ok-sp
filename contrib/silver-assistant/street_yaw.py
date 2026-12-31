"""Street camera alignment by bounded movement. No pointer or interaction input."""
import math,hashlib
from functools import lru_cache
from io import BytesIO
import numpy as np
import atlas_store as st
import grid_lane as lane
import grid_scout as scout
import city_routes as city
import city_travel as ct
import chest_run as ch
from client import Stop
from growth import ensure

FILE='street-yaw-v1.npz'
HASH='45ea383ff099341705947cf9228d9dda8992c457675946cb43dee29aa8dff77f'
CENTER=(3220.22705078125,1856.24853515625,32095.759765625)
TARGET=-136.
TOL=7.
GATE='hook10120'
TARGETS={GATE:TARGET,'hook2228':30.}
RADIUS=14.5
MAX=28


def tolerance(gate):
    return 4.5 if gate=='hook2228' else TOL


def error(angle,gate=GATE):
    return (TARGETS[gate]-angle+180)%360-180


@lru_cache(maxsize=1)
def load(p,key,digest,rev,roads):
    ensure(p.resolve()==p and 0<key[0]<8192,'转向地形文件异常')
    with p.open('rb') as fp:raw=fp.read(8193)
    ensure(hashlib.sha256(raw).hexdigest()==digest,'转向地形校验失败')
    with np.load(BytesIO(raw),allow_pickle=False) as db:
        h=db['h']
        ensure(str(db['network'])==roads and str(db['rev'])==rev and tuple(db['origin'])==CENTER
               and h.shape==(101,101) and h.dtype==np.int16 and abs(float(db['pitch'])-.512)<1e-6,
               '街道或转向地形版本不同')
    x,y=np.indices(h.shape)-50
    zone=h[np.hypot(x,y)*.512<=RADIUS+1.9]
    # All cells inside this disk are on one supported, nearly level surface.
    ensure(0<=int(zone.min()) and int(zone.max())-int(zone.min())<=400
           and int(h[50,50])==8000,'转向区域不再连续')


def clear(walls):
    path=st.BASE/FILE
    try:
        stat=path.stat()
        load(path,(stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns),HASH,st.REV,city.DIGEST)
    except (OSError,KeyError,ValueError,RuntimeError) as exc:raise Stop('无法核实街道转向地形') from exc
    for w in walls:
        ensure(math.dist(CENTER[:2],(w['x'],w['y']))>RADIUS+1.9+w.get('radius',11),
               '转向区域出现障碍，保留断点')


def on_route(track):
    near_xy=((track.p[:,:2]-CENTER[:2])**2).sum(axis=1)<=3.7**2
    return bool((near_xy & (abs(track.p[:,2]-CENTER[2])<=18) & (track.arc>=track.cursor)).any())


def near(f):
    return math.dist((f.x,f.y),CENTER[:2])


def pending(d):
    return 'yaw' in d and d['yaw'].get('phase')=='turn'


def validate(d,gate=GATE):
    state=d['yaw']
    ensure(type(state) is dict and gate in TARGETS and state.get('gate',GATE)==gate,'校正方向与目标不符')
    ensure(type(state) is dict and state.get('digest')==HASH and state.get('phase') in ('turn','ready','failed')
           and ct.point(state.get('origin')) and math.dist(state['origin'],CENTER[:2])<=3.7
           and type(state.get('pulses')) is int and 0<=state['pulses']<=MAX
           and type(state.get('steps')) is int and 0<=state['steps']<=360
           and type(state.get('stalls')) is int and 0<=state['stalls']<=2
           and type(state.get('misses')) is int and 0<=state['misses']<=2
           and ct.number(state.get('initial')) and ct.number(state.get('angle')),'校正断点格式异常')
    if pending(d):
        ensure(d.get('last')==state['origin'] and d.get('seconds')==0 and d.get('phase')=='walk'
               and ct.point(state.get('at')) and math.dist(state['at'],CENTER[:2])<=RADIUS,
               '校正区域与街道断点不符')
    if 'move' in state:
        cmd=state['move']
        ensure(pending(d) and type(cmd) is list and len(cmd)==2 and cmd[0] in scout.KEYS
               and ct.number(cmd[1]) and (.04<=cmd[1]<=.18 or (cmd[0] in ('A','D') and .56<=cmd[1]<=.88)),
               '校正按键断点异常')
    if state['phase']=='failed':
        ensure(ct.point(state.get('at')) and d.get('last')==state['at']
               and math.dist(state['at'],state['origin'])<=.85 and not d.get('seconds'),
               '转向未完成且未核实回到街道')
    if state['phase']=='ready':
        ensure(abs(error(state['angle'],gate))<=tolerance(gate),'转向回执不在目标角度')


def begin(f,z,gate=GATE):
    ensure(gate in TARGETS,'未标定该街道朝向')
    if near(f)>3.7 or abs(z-CENTER[2])>18:return
    return dict(gate=gate,digest=HASH,origin=[f.x,f.y],phase='turn',initial=f.angle,angle=f.angle,
                at=[f.x,f.y],steps=0,pulses=0,misses=0,stalls=0)


def check_motion(state,f):
    ensure(near(f)<=RADIUS and math.isfinite(f.angle),'离开转向平地')
    before=state['angle']
    x,y=f.x-state['at'][0],f.y-state['at'][1]
    delta=(f.angle-before+180)%360-180
    cmd=state.get('move')
    if not cmd:
        ensure(math.hypot(x,y)<=.9 and abs(delta)<=2,'校正前画面变化')
        return
    key,sec=cmd
    long=sec>.18
    u,v=lane.direction(before+45*scout.KEYS.index(key))
    along=x*u+y*v
    slip=abs(x*v-y*u)
    ensure(-.65<=along and math.hypot(x,y)<=21*sec+1.1 and
           slip<=((.45 if long else .22)*max(along,0)+1.05) and abs(delta)<=(32 if long else 5),
           '转向位移或角度异常，未重放上步')
    state['stalls']=state['stalls']+1 if along<.21 else 0
    if long:
        gate=state.get('gate',GATE)
        gain=abs(error(before,gate))-abs(error(f.angle,gate))
        state['misses']=state['misses']+1 if gain<2 else 0
    del state['move']


def plan(state,f):
    if state['stalls']>=2:raise Stop('转向时连续受阻')
    gate=state.get('gate',GATE)
    diff=error(f.angle,gate)
    exhausted=state['misses']>=2 or state['pulses']>=MAX
    returning=exhausted or abs(diff)<=tolerance(gate)
    sec=min(.88,max(.56,abs(diff)/16.))
    side='D' if diff>0 else 'A'
    u,v=lane.direction(f.angle+45*scout.KEYS.index(side))
    # Back up in short steps so the entire projected arc of the strafe,
    # including release travel and up to 32 degrees of yaw, fits in the disk.
    offset=10.5*sec
    target=state['origin'] if returning else (CENTER[0]-offset*u,CENTER[1]-offset*v)
    dist=math.dist((f.x,f.y),target)
    if returning and dist<=.85:
        state['phase']='ready' if abs(diff)<=tolerance(gate) else 'failed'
        return
    if not returning and dist<=.93:
        length=21*sec+1.1
        for turn in (-32,0,32):
            dx,dy=lane.direction(f.angle+45*scout.KEYS.index(side)+turn)
            ensure(math.dist((f.x+length*dx,f.y+length*dy),CENTER[:2])<=RADIUS,
                   '转向弧线余量不足')
        return [side,sec]
    key=f.direction(ch.point(*target))
    duration=min(.18,max(.04,dist/17.))
    u,v=lane.direction(f.angle+45*scout.KEYS.index(key))
    ensure(math.dist((f.x+(21*duration+1.1)*u,f.y+(21*duration+1.1)*v),CENTER[:2])<=RADIUS,
           '校正短步余量不足')
    return [key,duration]


def read(c,f,profile):
    import grid_grip,prism_task,field_runner
    a=c.grab().copy()
    g=grid_grip.fix(a)
    c.hold(.15)
    b=c.grab().copy()
    h=grid_grip.fix(b)
    ensure(grid_grip.stable(a,b,g,h) and h.distance(g)<.54 and f.distance(g)<.83
           and lane.delta(f.angle,h.angle)<2 and all(near(p)<=RADIUS and p.count>=16 and
           0<=p.error<.8 and 1.30<p.scale<1.44 for p in (g,h))
           and not any(prism_task.visible(im,profile) for im in (a,b))
           and not field_runner.ready(c),'转向时角色、位置、方向或持物状态变化')
    return h


def execute(c,m,d,f,obstacles,profile,guard,persist,gate=GATE):
    state=d['yaw']
    validate(d,gate)
    if state['phase']=='failed':
        guard()
        clear(obstacles+ch.paths.failed())
        f=read(c,f,profile)
        ensure(math.dist((f.x,f.y),state['origin'])<=.85 and abs(error(f.angle,gate))<=tolerance(gate),
               '上次校正未收敛，未重放转向动作')
        state.update(phase='ready',angle=f.angle,at=[f.x,f.y])
        d.update(last=state['at'],recent=[],stalls=0)
        persist(m,d)
        return f
    while pending(d):
        guard()
        clear(obstacles+ch.paths.failed())
        f=read(c,f,profile)
        check_motion(state,f)
        state.update(at=[f.x,f.y],angle=f.angle)
        cmd=plan(state,f)
        if not cmd:
            d.update(last=[f.x,f.y],recent=[],stalls=0)
            persist(m,d)
            ensure(state['phase']=='ready','镜头没有跟随，校正已停止，未挂钩')
            return f
        ensure(state['steps']<360 and d['steps']<ct.step_limit({'gateway':gate},d),'校正步数耗尽')
        state.update(move=cmd,steps=state['steps']+1,pulses=state['pulses']+int(cmd[1]>.18))
        d['steps']+=1
        persist(m,d)
        guard()
        import grid_grip,prism_task
        frame=c.grab()
        fresh=grid_grip.fix(frame)
        ensure(near(fresh)<=RADIUS and fresh.distance(f)<.42 and lane.delta(fresh.angle,f.angle)<1.5
               and fresh.count>=16 and 0<=fresh.error<.8 and not prism_task.visible(frame,profile),
               '校正按键前位置或方向变化')
        clear(obstacles+ch.paths.failed())
        c.walk(*cmd)
        c.hold(.4 if cmd[1]>.18 else .12)
        f=ct.fix(c,None)
