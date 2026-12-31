"""Optional, one-attempt grid pickup at a verified scout endpoint. No release, throw or reset."""
import json,math,time
import atlas_store as st
import chest_run as ch
import grid_chain as chain
import grid_grip as grip
import grid_scout as scout
import prism_task as prism
from client import Stop,np
from growth import ensure
from vision import Page,words,exploring,same_spot


def pin(m):
    return st.WORLD/('电网试抓-'+m.id+'.json')


def check(at,m):
    data=scout.validate(m)
    pair=chain.binding(at,m)
    ensure(pair and pair[1]==data and st.progress().get(pair[0].id) not in scout.PENDING,
           '没有匹配的未完成电网与宝箱')
    return data


def near(f,m,data):
    core=data['points']['core']
    return (grip.lift.valid_fix(f) and scout._distance(f,data['scout'][-1])<=1.65 and
            5<=scout._distance(f,core)<=11 and abs(grip.cam.error(scout.heading(f,core),f.angle))<=12
            and 7<f.distance(m)<110)


def aligned(frame,ref):
    if not exploring(frame):return
    obj=grip.candidate(frame,ref)
    if not obj:return
    hud=Page(words(frame,(1580,700,1917,990),1.8))
    hud.guard()
    if (not hud.find('抓取',region=(1800,764,1846,800),minimum=.61)
            or not hud.find('观察',region=(1800,810,1846,840),minimum=.5)
            or grip.cam.match(frame[769:844,1797:1876],ref['walk'])<=.965
            or hud.any('放下','投掷','取消','使用')):return
    return obj


def holding(c,m,data,profile):
    readings=[]
    def verify(a,f):
        ensure(near(f,m,data) and prism.visible(a,profile) and grip.carried(a),'未确认持有电激核心')
        page=Page(words(a,(1640,903,1919,1070),1.0))
        page.guard()
        ensure(prism.hold_controls(a,page) and not ch.grid_departure(a),'没有确认握持栏和电网区域')
        d=grip.meters(a)
        ensure(type(d) is int and abs(f.distance(m)/2.56-d)<=4 and (not readings or readings[0]==d),
               '电网距离与握持位置不符')
        readings.append(d)
    _,f=grip.pair(c,verify)
    return f,readings[0]


def saved(m,data):
    path=pin(m)
    if not path.exists():return
    ensure(path.is_file() and path.resolve()==path and 0<path.stat().st_size<=4096,'试抓凭据异常')
    try:d=json.loads(path.read_text('utf8'))
    except (OSError,ValueError) as exc:raise Stop('试抓记录损坏，禁止重试') from exc
    ensure(isinstance(d,dict) and ('delivery' not in d or
           (d.get('phase')=='held' and isinstance(d['delivery'],dict) and bool(d['delivery'])))
           and d.get('id')==m.id and d.get('instance')==data['instance']
           and d.get('revision')==st.REV and d.get('index')==scout._INDEX
           and d.get('phase') in ('issued','held') and d.get('source'),'试抓记录不匹配，禁止重试')
    return d


def verify(c,at,m,d,data,profile,save,*,policy=None):
    previous=saved(m,data)
    ensure(previous,'没有本次试抓记录')
    observe=policy.holding if policy else holding
    validate=policy.check if policy else check
    f,distance=observe(c,m,data,profile)
    ensure(validate(at,m)==data and previous==saved(m,data),'握持核验期间目标已变')
    st.write_json(pin(m),dict(previous,phase='held',confirmed=d['ticket']))
    d.update(gripped=True,confirmed_frames=2,meters=distance,position=[f.x,f.y],
             source=previous['source'],recovered=previous['source']!=d['ticket'])
    if policy is not None:d['held_yaw']=float(f.angle)
    save('已握持核心')
    return m.id+' 双帧核实电激核心已握持。未投掷、放置或开箱'


def take(c,at,m,d,data,profile,ref,save,*,policy=None):
    validate=policy.check if policy else check
    position=policy.near if policy else near
    ensure(validate(at,m)==data and not saved(m,data),'上次试抓尚未核验，不重复按键')
    marks=[]
    def see(a,f):
        obj=aligned(a,ref)
        ensure(obj and position(f,m,data) and (not marks or math.dist(obj,marks[0])<4),
               '电激核心外观、站位或抓取提示不符')
        distance=grip.core.meters(a,1.55 if not marks else 2.5)
        ensure(type(distance) is int and distance==d['meters']
               and (policy.distance(f,m,distance) if policy else abs(f.distance(m)/2.56-distance)<=4),
               '抓取前任务距离有冲突')
        p=Page(words(a,(333,170,1652,855),1.05))
        p.guard()
        ensure(not p.any('交谈','翻找','确认','领取','开启','放下','拾取','调查','支付','投掷',
                         '对话','传送','重置','挑战','消耗','购买','兑换'),'有其他交互，未抓取')
        marks.append(obj)
    a,f=grip.pair(c,see)
    ensure(not grip.field_runner.ready(c),'跑图角色变化')
    with c.scene_interval():
        b=c.grab()
        g=grip.fix(b)
        obj=grip.aligned(b,ref)
        x,y=marks[-1]
        ensure(obj and math.dist(obj,marks[-1])<4 and position(g,m,data) and grip.stable(a,b,f,g)
               and same_spot(a,b,(x,y-82),80,14) and same_spot(a,b,(1838,803),36,29)
               and not prism.visible(b,profile),'抓取前画面或位置变化')
        ensure(validate(at,m)==data,'电网数据变化')
        if d.get('carry'):
            import grid_delivery
            ensure(grid_delivery.approach(data,g,ch.paths.failed()) is None,'握持通路或站位变化')
        intent=dict(id=m.id,instance=data['instance'],revision=st.REV,index=scout._INDEX,
                    phase='issued',source=d['ticket'],pose=[g.x,g.y,g.angle])
        if policy:intent.update(policy.extra)
        # Exclusive creation: a crash at any point can never arm another left click.
        try:
            with pin(m).open('x',encoding='utf8') as out:json.dump(intent,out)
        except FileExistsError as exc:raise Stop('已尝试抓取，只可复核') from exc
        save('抓取待核验')
        # The planner and checkpoint writes can outlast a UI transition.
        last=c.grab()
        now=grip.fix(last)
        current=grip.aligned(last,ref)
        ensure(current and math.dist(current,obj)<4 and position(now,m,data) and grip.stable(b,last,g,now)
               and now.distance(g)<.35 and same_spot(b,last,(1838,803),36,29)
               and not prism.visible(last,profile) and saved(m,data)==intent and (not policy or validate(at,m)==data),
               '记录后场景变化，不发送左键')
        try:
            c.button('L',True)
            start=time.monotonic()
            for _ in range(12):
                c.hold(.107)
                if prism.visible(c.grab(),profile) or time.monotonic()-start>1.39:break
        finally:c.button('L',False)
    c.hold(.8)
    return verify(c,at,m,d,data,profile,save,policy=policy)
