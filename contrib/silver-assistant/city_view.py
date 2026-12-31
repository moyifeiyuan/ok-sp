"""Try other visible positions around a street box. Only chest_run may press F."""
import math
import numpy as np
import city_routes as city
import city_travel as ct
import chest_run as ch
import field_runner
import prism_task
from client import ROOT
import grid_lane as lane
import grid_scout as scout
from growth import ensure

LIMIT=3
PULSES=(.06,.04)


def state(d):
    seen=d.get('views',[])
    pending=d.get('view_vector')
    ensure(type(d.get('view_stalled',False)) is bool and type(seen) is list and len(seen)<=LIMIT and all(ct.point(p) for p in seen)
           and (pending is None or (ct.point(pending) and .99<math.hypot(*pending)<1.01
                and seen and seen[-1]==d['last'] and d.get('view_seconds') in PULSES))
           and ('view_seconds' in d)==('view_vector' in d) and ('view_vector' not in d or pending is not None)
           and (not seen or d['phase']=='arrival'),'箱前观察断点无效')
    return seen,pending


def swept(chart,a,feet,safe,f,dx,dy,length):
    u,v=f.x+dx*length,f.y+dy*length
    q=lane.cell(a,u,v)
    return (lane.inside(a,q) and safe[q] and abs(chart.row(q,4)[2]-chart.z)<=48
            and lane.clear(a,feet,f.x,f.y,u,v))


def choose(chart,f,walls,seen,speed):
    if len(seen)>=LIMIT or not chart.near(f):return
    a,feet,safe=chart.local(walls)
    start=lane.cell(a,f.x,f.y)
    if not safe[start]:return
    # Never invent another line of sight by dilating the arrival mask.
    goals=np.argwhere(chart.goal & safe)
    if len(goals)<2:return
    gx,gy=a.x[tuple(goals.T)],a.y[tuple(goals.T)]
    tried=seen+[[f.x,f.y]]
    choices=[]
    for i,key in enumerate(scout.KEYS):
        dx,dy=lane.direction(f.angle+45*i)
        for sec in PULSES:
            u,v=f.x+dx*speed*sec,f.y+dy*speed*sec
            gap=min(math.hypot(u-x,v-y) for x,y in tried)
            if gap<.45 or math.hypot(u-chart.x,v-chart.y)>3.55:continue
            goal_error=float(np.min(np.hypot(gx-u,gy-v)))
            if goal_error>.44:continue
            reach=21*sec+.4
            if city.blocked((f.x,f.y),(f.x+dx*reach,f.y+dy*reach),walls,.8):continue
            if not all(swept(chart,a,feet,safe,f,dx,dy,d) for d in (sec*10,sec*speed,reach)):continue
            if math.hypot(f.x+dx*reach-chart.x,f.y+dy*reach-chart.y)>4.2:continue
            if float(np.min(np.hypot(gx-(f.x+dx*reach),gy-(f.y+dy*reach))))>1.14:continue
            score=gap-.35*math.hypot(u-chart.x,v-chart.y)-.4*goal_error
            choices.append((score,key,sec,dx,dy))
    if choices:return max(choices)[1:]


def obstacles(d):
    current=ct.walls(ch.paths.failed())
    return city.panels()+d['walls']+[w for w in current if w not in d['walls']]


def at_prompt(c,chart,m,f,track,d,profile,guard):
    if (track.arc[-1]-track.cursor>5. or not chart.matches(m)
            or not chart.prompt_site(f) or track.p[-1,3]!=4):return
    import gate_route
    if gate_route.near_panel(f,m):return
    first=ch.prompt(c.grab(),m)
    if not first:return
    guard()
    c.sleep(.28)
    g=ct.fix(c,f)
    ensure(g.distance(f)<.45 and chart.prompt_site(g),'箱前提示出现但位置未稳定')
    frame=c.grab()
    second=ch.prompt(frame,m,2.3)
    ensure(second and first[0]==second[0] and math.dist(first[1],second[1])<=4
           and not prism_task.visible(frame,profile),'箱前提示变化，未移动')
    guard()
    d.update(phase='arrival',last=[g.x,g.y],stationary=True)
    return g


def arrival(chart,f,d):
    _,vec=state(d)
    if d.get('stationary') is True:
        ensure(not vec and not d.get('views') and chart.prompt_site(f),'静止开箱站位变化')
    else:ensure(chart.near(f),'箱前位置已改变')
    if vec is None:
        ensure(math.dist(d['last'],(f.x,f.y))<=1.25,'箱前位置已改变')
        return
    x,y=d['last']
    dx,dy=vec
    length=(f.x-x)*dx+(f.y-y)*dy
    lateral=abs((f.x-x)*dy-(f.y-y)*dx)
    a,feet,safe=chart.local(obstacles(d))
    ensure(-.30<=length<=d['view_seconds']*21+.58 and lateral<=.48
           and safe[lane.cell(a,f.x,f.y)] and lane.clear(a,feet,x,y,f.x,f.y),
           '箱前换位超出范围，保留断点')


def settle(c,m,chart,f,d,data):
    arrival(chart,f,d)
    if 'view_vector' not in d:return f
    g=ct.fix(c,f)
    arrival(chart,g,d)
    ensure(g.distance(f)<.42,'箱前换位尚未站稳')
    moved=math.dist(d['last'],(g.x,g.y))
    ensure(ct.read(m,data)==d,'箱前断点变化，未覆盖')
    d.pop('view_vector')
    d.pop('view_seconds')
    d.update(last=[g.x,g.y],view_stalled=moved<.32)
    ct.save(m,d)
    return g


def active(frame):
    path=field_runner.profile()
    if not path.is_file():return False
    try:
        with np.load(path,allow_pickle=False) as refs:
            return field_runner.state(frame,refs).startswith('active')
    except (ValueError,KeyError,OSError):return False


def guard(c,at,m,d,data,record):
    import city_chest as cc, collection as co
    co.recheck(at,d,m)
    live=co.load(co.hold.NAME if d.get('isolation') else '宝箱巡查')
    ensure(not c.cancel.is_set() and not live.get('pending') and live.get('phase')=='核对交互'
           and all(live.get(k)==d.get(k) for k in ('ticket','target','street_leg','opened','isolation'))
           and ch.budget(d)>0 and at.db.get(m.id)==m and cc.allowed(at,m,d.get('isolation'),ch.progress(),co.load('开箱记录'))
           and ct.read(m,data)==record,'箱前任务发生变化，未继续')


def no_key(frame,profile):
    # Missing OCR alone does not mean there is no interaction. Check the
    # independent F glyph and reject other labels even when they are faint.
    ensure(ch.exploring(frame) and not ch.icon_rows(frame) and not prism_task.visible(frame,profile),
           '箱前界面变化、正在持物或已有奖励')
    with np.load(ROOT/'chest_key.npz',allow_pickle=False) as refs:
        ensure(ch.score(frame[420:733,906:989],refs['key'])<.78,'检测到其他交互键，未换位')


def quiet(frame,profile):
    no_key(frame,profile)
    p=ch.Page(ch.words(frame,(0,0,1919,1039)))
    p.guard()
    ensure(not p.any('消耗','钥匙','花费','领取','交谈','确认','兑换','已获得','解锁','打开商店','钩索','升跃装置','是否'),
           '箱前存在其他交互，未换位')
    ensure(not ch.words(frame,(895,410,1470,742),1.6),'箱前提示含义不明，未换位')


def verify(c,at,m,f,d,chart):
    """After a missing first prompt, settle and inspect before moving.

    A changing second frame, price, conflicting interaction or incomplete
    observation never triggers a second approach or another interaction.
    """
    import city_chest as cc,gate_route
    data=cc.context(m.id,d['street_leg']['source'])
    record=ct.read(m,data)
    ensure(record.get('phase')=='arrival' and 'view_vector' not in record,'箱前尚未完成定位')
    arrival(chart,f,record)
    if record.get('stationary') is True:
        from types import SimpleNamespace
        guard(c,at,m,d,data,record)
        if not ch.opening(c,m,f,detect=ch.prompt,street=SimpleNamespace(near=chart.prompt_site)):return False
        guard(c,at,m,d,data,record)
        return True
    ensure(chart.near(f),'偏离箱前站位')
    profile=prism_task.profile()
    while True:
        captures=[]
        def detect(frame,box,zoom=1.6):
            found=ch.prompt(frame,box,zoom)
            captures.append((frame,found))
            return found
        if ch.opening(c,m,f,detect=detect,street=chart):
            guard(c,at,m,d,data,record)
            return True
        if len(captures)!=1 or captures[0][1] or gate_route.near_panel(f,m):return False
        quiet(captures[0][0],profile)
        c.hold(.28)
        g=ct.fix(c,f)
        ensure(g.distance(f)<.42 and chart.near(g),'箱前未站稳，暂停换位')
        frame=c.grab()
        if ch.prompt(frame,m,2.3):
            # A late label is only a reason to run the original two-frame gate.
            if not ch.opening(c,m,g,detect=ch.prompt,street=chart):return False
            guard(c,at,m,d,data,record)
            return True
        quiet(frame,profile)
        if record.get('view_stalled'):return False
        seen,_=state(record)
        move=choose(chart,g,obstacles(record),seen,record['speed'])
        if not move:return False
        ensure(active(frame) and not gate_route.near_panel(g,m),'未核实跑图角色或遇到门栏，暂停换位')
        current=ct.fix(c,g)
        ensure(current.distance(g)<.36 and lane.delta(g.angle,current.angle)<2 and chart.near(current),
               '箱前方向或位置变化，未换位')
        guard(c,at,m,d,data,record)
        move=choose(chart,current,obstacles(record),seen,record['speed'])
        if not move:return False
        last=c.grab()
        no_key(last,profile)
        ensure(active(last) and not gate_route.near_panel(current,m),'换位前角色或门栏状态变化')
        key,sec,dx,dy=move
        # Reserve the pulse before walking. After interruption only observe
        # the outcome, never replay a pulse of unknown disposition.
        here=[current.x,current.y]
        record.update(last=here,views=seen+[here],view_vector=[dx,dy],view_seconds=sec)
        ct.save(m,record)
        c.log(f'{m.id} 箱前未见交互，尝试换位 {len(seen)+1}/{LIMIT}')
        c.walk(key,sec)
        f=settle(c,m,chart,ct.fix(c,current),record,data)
        guard(c,at,m,d,data,record)
        d.update(last=[f.x,f.y])
        ch.save_report(d)
