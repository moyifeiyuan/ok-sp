"""Local grid survey. A static route never authorizes a grab, throw or chest interaction."""
import hashlib
import json
import math

import atlas_store as st
from client import Stop
from growth import ensure

# Bound to the reviewed private export for this machine. Never package the local data.
_INDEX = '0a54a8eea95405668e00967495a70d2d0a467314c672f8d3a0be2959e5bf8618'
FILE = '电网核心探路.json'
KEYS = ('W','WD','D','SD','S','SA','A','WA')
PENDING = ('已确认','操作待定','待核验')


def layout(m):
    if not m or m.item!='explore_grid' or not m.walkable:
        return None
    path=st.WORLD/'电网空间.json'
    try:
        if not path.is_file() or path.resolve()!=path or path.stat().st_size>65536:
            return None
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=_INDEX:
            return None
        data=json.loads(raw)
        row=data['grids'].get(m.id)
        if (data['revision']!=st.REV or data['schema']!=1 or not row
                or row['id']!=m.id or row['at']!=[m.x,m.y]):
            return None
        return row
    except (OSError,ValueError,RuntimeError):
        return None


def describe(m):
    data=layout(m)
    if not data:return None
    p=data['points']
    return dict(instance=data['instance'],coordinates='平面地图像素和世界高度',points=p,
                core_views=data['core_views'],pedestal_views=data['base_views'],
                height_delta=round(p['core'][2]-p['pedestal'][2],1),
                scout_points=len(data.get('scout',[])),verified=False)


def record():
    path=st.WORLD/FILE
    if not path.exists():return {}
    value=json.loads(path.read_text('utf8'))
    ensure(type(value) is dict,'电网复核记录格式异常')
    return value


def result(ident,ticket):
    import re
    if type(ident) is str and re.fullmatch('SP[0-9]{1,6}',ident):
        import collection
        row=collection.load('观察核心-'+ident)
        if row and row.get('ticket')==ticket:return row
    return record()


def complete(d,ident,ticket):
    if 'vantage' in d:
        import grid_vantage
        if d.get('hook_source'):
            import grid_hook
            row=grid_hook.saved()
            if not (row.get('phase')=='已看到核心' and row.get('ticket')==ticket and row.get('grid')==ident
                    and row.get('source')==d['hook_source'] and row.get('observer')==d.get('checksum')):return False
        return bool(ticket and d.get('ticket')==ticket and d.get('id')==ident and d.get('index')==_INDEX
                    and grid_vantage.complete(d))
    if d.get('carry'):
        return bool(ticket and d.get('ticket')==ticket and d.get('id')==ident and d.get('index')==_INDEX
                    and d.get('grab') is True and d.get('gripped') is True and d.get('source')
                    and d.get('phase')=='已复核屏障解除' and d.get('confirmed_frames')==2
                    and d.get('delivered') is True and d.get('signal')=='shield_absent' and d.get('holding') is False
                    and d.get('carry_steps',0)>0 and d.get('solved') is False and d.get('collected') is False)
    return bool(ticket and d.get('ticket')==ticket and d.get('id')==ident and d.get('index')==_INDEX
                and ((not d.get('grab') and d.get('phase')=='已看到核心') or
                     (d.get('grab') is True and d.get('phase')=='已握持核心' and d.get('gripped') is True
                      and d.get('source'))) and d.get('confirmed_frames')==2
                and d.get('solved') is False and d.get('collected') is False)


def walking(at,m):
    data=layout(m)
    if data and not data.get('scout'):
        import grid_vantage
        return grid_vantage.check(at,m)
    return validate(m)


def validate(m):
    data=layout(m)
    ensure(data and data.get('scout'),'地图版本、目标或核心观察路线尚未核实')
    ensure(st.progress().get(m.id) not in PENDING,'目标已完成或要先核对')
    return data


def _distance(f,p):
    return math.hypot(f.x-p[0],f.y-p[1])


def locate(f,line,*,adjust=False):
    if not (f.count>=16 and 0<=f.error<.8 and 1.30<f.scale<1.44 and math.isfinite(f.angle)):
        raise Stop('地图定位质量不足')
    closest=min(range(len(line)),key=lambda i:_distance(f,line[i]))
    ensure(_distance(f,line[closest])<=1.50 or (adjust and _distance(f,line[-1])<=2.15),'不在已计算的观察走廊，停止移动')
    return closest


def heading(f,goal):
    return math.degrees(math.atan2(goal[0]-f.x,f.y-goal[1]))%360


def next_step(f,line,i):
    """Short feedback steps. No interpolation through bends or recovery by blind lateral input."""
    if _distance(f,line[-1])<=1.55:return None
    dest=line[min(len(line)-1,i+7)]
    look=line[i:min(len(line),i+13)]
    # Evaluate nearby key directions at two speeds, including the points midway through the step.
    candidates=[]
    for n,key in enumerate(KEYS):
        angle=math.radians(f.angle+45*n)
        for seconds in (.10,.14,.18):
            dx=math.sin(angle)*seconds
            dy=-math.cos(angle)*seconds
            def advance(speed):
                return f.x+dx*speed,f.y+dy*speed
            drift=max(min(math.dist(advance(s),q[:2]) for q in look) for s in (5,9,11,13,15,16,17,18,19,20,21))
            if drift>1.36:continue
            score=math.dist(advance(16),dest[:2])+.42*drift
            if score+.25<_distance(f,dest):
                candidates.append((score,key,seconds))
    ensure(candidates,'弯道余量不足，没有安全的短步')
    _,key,seconds=min(candidates)
    return key,seconds


def observe(c,m,line,old=None,*,adjust=False):
    import chest_run as ch
    import grid_core
    import numpy as np

    f=ch.position(c,old,walk_only=True)
    i=locate(f,line,adjust=adjust)
    frames=[]
    distances=[]
    for scale in (1.55,2.5):
        a=c.grab().copy()
        distances.append(grid_core.meters(a,scale))
        frames.append(a)
        c.hold(.14)
    ensure(not np.array_equal(frames[0][:950],frames[1][:950]),'画面未刷新')
    meters=distances[0]
    ensure(type(meters) is int and meters==distances[1] and 0<=meters<=45,'没有连续确认故障电网任务')
    g=ch.position(c,f,walk_only=True)
    j=locate(g,line,adjust=adjust)
    ensure(abs(j-i)<=2 and g.distance(f)<.85 and abs((g.angle-f.angle+180)%360-180)<4,'角色尚未稳定')
    # Close to the chest, the event meter can still indicate a different floor.
    ensure(g.distance(m)>7 or meters<=4,'任务距离与平面位置冲突，请先复核楼层')
    return g,j,meters,frames


def run(c,at,m,ticket,*,grip=False,carry=False,guard=None):
    import chest_routes
    import field_runner
    import grid_core
    from chest_run import point
    ensure(type(grip) is bool,'抓取选项须为布尔值')
    import grid_catch as catch
    data=catch.check(at,m) if grip else walking(at,m)
    ensure(type(carry) is bool and (not carry or grip),'搬运须明确启用试抓')
    if not data.get('scout'):
        import grid_vantage
        return grid_vantage.run(c,at,m,ticket)
    if carry:
        import grid_delivery as delivery,grid_carry
        ensure(grid_carry.chart(data) is not None,'缺少本机搬运地形')
    prior=catch.saved(m,data)
    ensure(carry or not (prior and prior.get('delivery')),'搬运待复核，禁止按抓取起点恢复')
    ensure(grip or not prior,'已有电网试抓记录，禁止按探路路线移动')
    if grip:
        profile=catch.prism.profile()
        if not prior:ref=catch.grip.references()
    line=data['scout']
    goal=data['points']['core']
    ensure(at.db.get(m.id)==m,'机关已更换')
    c.begin()
    d=dict(id=m.id,ticket=ticket,index=_INDEX,phase='定位',steps=0,solved=False,collected=False)
    def save(phase):
        d['phase']=phase
        st.write_json(st.WORLD/FILE,d)
    if grip:
        d.update(grab=True,carry=carry)
        if carry and prior and prior['phase']=='held':
            return delivery.run(c,at,m,d,data,profile,save)
        if prior:
            save('抓取待核验')
            result=catch.verify(c,at,m,d,data,profile,save)
            return delivery.run(c,at,m,d,data,profile,save) if carry else result
        ensure(not catch.prism.visible(c.grab(),profile),'已在握持，未执行试抓')
    old=None
    prev=None
    misses=0
    switches=adjusts=0
    while True:
        validate(m)
        ensure(not catch.saved(m,data),'已有电网试抓记录，不继续走位')
        if grip:ensure(catch.check(at,m)==data,'关联目标变化')
        f,i,meters,frames=observe(c,m,line,old,adjust=bool(adjusts))
        d.update(position=[round(f.x,2),round(f.y,2)],cursor=i,meters=meters,
                 bearing=round(heading(f,goal),1),remaining=len(line)-1-i)
        save('探路')
        if prev is not None:
            misses=misses+1 if i<=prev else 0
            if f.distance(old)>5 or i<prev-2 or misses>=2:
                save('位移异常')
                raise Stop('位移异常或连续卡住，不继续尝试')
        action=None if adjusts else next_step(f,line,i)
        adjusting=carry and action is None
        if adjusting:
            action=delivery.approach(data,f,chest_routes.failed())
            if action:
                adjusts+=1
                ensure(adjusts<=5,'抓取位置微调未收敛')
        if action is None:
            if grip:
                if guard:guard('pickup')
                result=catch.take(c,at,m,d,data,profile,ref,save)
                return delivery.run(c,at,m,d,data,profile,save) if carry else result
            if abs((heading(f,goal)-f.angle+180)%360-180)<=24 and 5<=_distance(f,goal)<=11:
                hits=[grid_core.detect(frame) for frame in frames]
                if all(hits) and math.dist(*hits)<=20 and all(abs(x-960)<420 for x,y in hits):
                    d.update(confirmed_frames=2)
                    save('已看到核心')
                    return m.id+' 已在核心观察点连续识别到目标，未抓取或开箱'
            save('待核实视角')
            return m.id+' 到达候选观察点，画面证据不足，未交互'
        ensure(d['steps']<54,'超过本次探路步数')
        ensure(not chest_routes.obstructed(f,[point(*p[:2]) for p in line[i:i+9]],chest_routes.failed()),
               '前方已有受阻记录，暂停探路')
        ensure(field_runner.profile().is_file(),'跑图角色尚未标定')
        if field_runner.ready(c):
            switches+=1
            ensure(switches<=1,'跑图角色反复切换')
            old=f
            prev=None
            continue
        validate(m)
        d['steps']+=1
        save('短步前')
        old,prev=f,None if adjusting else i
        c.walk(*action)
        c.hold(.75)
