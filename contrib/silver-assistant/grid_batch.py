"""Optional first stop for CollectAll. A puzzle and its reward count as one chest."""
import math
import numpy as np
import atlas_store as st
import chest_run as ch
import city_travel as ct
import collection as co
import grid_prize as prize
import grid_lane as lane
import grid_chain as chain
from client import Stop
from growth import ensure

# Reviewed return from the platform to a street vertex. No inferred puzzle links.
EXITS={11261005:(33423,(2666.8911,2636.0815,32263.459))}


def permitted(at,m,box,scope):
    if not scope:return True
    # Ordinary targets still use hold.permitted. This branch requires a
    # separately bound event, an explicit option and the same geographic hold.
    return all(q.zone and q.zone not in scope['zones'] and q.id not in scope['held']
               and all(q.dist(at.db[k].x,at.db[k].y)>36 for k in scope['held']) for q in (m,box))


def marker(m,pair,d):
    box,data,link=pair
    return ct.digest([st.REV,chain.DIGEST,prize.scout._INDEX,prize.platform.DIGEST,
                      lane.gc.DIGEST,ct.city.DIGEST,m.id,box.id,data['instance'],link,
                      EXITS.get(data['instance']),d['goal'],d.get('isolation')])


def validate(at,d,grids=None):
    leg=d.get('grid_leg')
    ensure(grids is not False and type(leg) is dict and leg.get('stage') in ('puzzle','return')
           and d.get('phase')=='寻路' and d.get('all_mode') is True and d.get('ids')==[]
           and d.get('safes') is False and not any(d.get(k) for k in
           ('hook_leg','hook_watch','street_leg','pending','uncertain','grid_result'))
           and type(leg.get('grid')) is str and leg['grid'] in at.db
           and type(d.get('goal')) is int and 1<=d['goal']<=293,'电网收集需原任务和跨区解谜选项')
    m=at.db[leg['grid']]
    pair=chain.binding(at,m)
    ensure(pair and leg.get('digest')==marker(m,pair,d) and d.get('target')==pair[0].id
           and permitted(at,m,pair[0],d.get('isolation')),'电网解谜目标或旧区范围已变化')
    box=pair[0]
    raw=prize.read(m.id)
    pin=prize.catch.saved(m,pair[1])
    if pin or raw:
        ensure(pin and leg.get('pickup') and pin.get('source')==leg['pickup']
               and (not raw or raw.get('source')==leg['pickup']),
               '电网核心抓取凭据不属于本批')
    if raw.get('phase') in ('pending','done'):
        ensure(leg.get('issued') and raw.get('issued')==leg['issued'] and raw.get('chest')==box.id,
               '电网开箱凭据不属于本批，禁止重试')
    if leg['stage']=='return':
        ensure(d['opened']==[box.id] and d['goal']>1 and prize.complete(m.id,leg.get('settled'))
               and co.valid_receipts(d,co.load('开箱记录'),st.progress()),'离开箱台前缺少本批完整奖励')
    else:ensure(d.get('opened')==[],'电网必须是本批首站')
    return m,pair,raw


def guard_pending(at,current,grids,pending,count):
    m,pair,raw=validate(at,current,grids)
    ensure(current['goal']==count,'请保持原电网收集上限')
    # Only this exact reservation can enter the read-only settlement path.
    if raw.get('phase')=='pending':
        prize.validate(at,m)
        return [k for k in pending if k!=pair[0].id]
    return pending


def anchor(data):
    node,expected=EXITS[data['instance']]
    graph=ct.city.network()
    ensure(node<len(graph.p) and math.dist(graph.p[node],expected)<.1,'箱台出口路网不匹配')
    return expected


def exit_route(app,f,goal):
    a=app.a
    p=lane.cell(a,f.x,f.y)
    ensure(lane.inside(a,p) and app.valid[p],'不在箱台返程地面')
    start=np.zeros_like(app.valid)
    start[p]=True
    app.goal=a.spot(goal,1.15)&app.safe&(abs(32260+a.h.astype(float)/100-goal[2])<18)
    path=lane.gc.connect(a.h,app.safe|start,start,app.goal,a.flora,limit=6500,step_ok=prize.platform.lip)
    ensure(path and len(path)<=60,'箱台至街道未连通')
    return [(float(a.x[q]),float(a.y[q])) for q in path]


def choices(at,f,count,scope):
    result=[]
    for key in sorted(chain.table()):
        m=at.db.get(key)
        pair=chain.binding(at,m)
        if not pair:continue
        box,data,_=pair
        if not data.get('scout') or not permitted(at,m,box,scope):continue
        if count>1 and data['instance'] not in EXITS:continue
        if any(st.progress().get(q.id) in (*ch.FINAL,'受阻') for q in (m,box)):continue
        try:
            _,prior=prize.validate(at,m)
            if prior or prize.catch.saved(m,data) or ct.read(m,data):continue
            blocks=ch.paths.failed()
            carry=lane.Lane(data,blocks,f.angle).route()
            from atlas_cv import Fix
            probe=Fix(*carry.path[-1],f.angle,1.36,20,.25)
            app=prize.platform.Approach(data,box,blocks)
            platform=app.route(probe)
            back=[]
            if count>1:
                probe=Fix(*platform[-1],f.angle,1.36,20,.25)
                back=exit_route(app,probe,anchor(data))
            distance=0.
            if not ct.corridor(f,data):
                _,line,track=ct.start(f,m,data,{})
                track.locate(f)
                distance=round(float(track.arc[-1]),2)
            result.append(dict(grid=m.id,chest=box.id,zone=m.zone,street_px=distance,
                               carry_nodes=len(carry.path),platform_nodes=len(platform),return_nodes=len(back),
                               inputs=0,verified=False))
        except Stop:continue
    return sorted(result,key=lambda v:(v['street_px'],v['grid']))


def fresh(d):
    return not d or d.get('phase') in co.hold.CLOSED or (d.get('phase')=='找箱' and not d.get('opened')
            and not d.get('target') and not d.get('skipped') and not d.get('grid_result'))


def preview(at,count,scope):
    d=co.load(co.hold.NAME if scope else '宝箱巡查')
    if 'grid_leg' in d:
        m,pair,raw=validate(at,d,True)
        return [dict(grid=m.id,chest=pair[0].id,phase=d['grid_leg']['stage'],
                     verify_only=raw.get('phase') in ('pending','done'),inputs=0,verified=False)]
    if not fresh(d):return []
    pos=co.load('上次定位')
    if not ct.point([pos.get('x'),pos.get('y')]) or not ct.number(pos.get('angle')):return []
    from atlas_cv import Fix
    return choices(at,Fix(pos['x'],pos['y'],pos['angle'],1.36,20,.25),count,scope)


def recheck(at,d):
    co.recheck(at,d)
    ensure(co.load(co.hold.NAME if d.get('isolation') else '宝箱巡查')==d,'电网批次已变化，停止操作')


def depart(c,at,d,pair):
    box,data,_=pair
    goal=anchor(data)
    leg=d['grid_leg']
    profile=prize.catch.prism.profile()
    for _ in range(12):
        if not ch.icon_rows(c.grab()):break
        c.hold(.35)
    else:raise Stop('仍有奖励提示，暂缓离开箱台')
    while True:
        recheck(at,d)
        f=ct.fix(c,None)
        ensure(ct.point(leg.get('last')) and type(leg.get('steps')) is int and 0<=leg['steps']<=32
               and type(leg.get('stalls')) is int and 0<=leg['stalls']<=2,'箱台返程断点异常')
        sec=leg.get('seconds',0)
        ensure(ct.number(sec) and 0<=sec<=.15,'箱台返程步长异常')
        moved=math.dist(leg['last'],(f.x,f.y))
        ensure(moved<=sec*21+.9,'返程断点偏移过大')
        stalls=leg['stalls']
        if sec:
            ensure(ct.number(leg.get('heading')),'返程断点缺少按键方向')
            dx,dy=lane.direction(leg['heading'])
            x,y=f.x-leg['last'][0],f.y-leg['last'][1]
            ensure(abs(x*dy-y*dx)<1.1 and x*dx+y*dy>-.4,'箱台返程位移方向异常')
            stalls=stalls+1 if moved<.26 else 0
        app=prize.platform.Approach(data,box,ch.paths.failed()+ct.city.panels())
        path=exit_route(app,f,goal)
        ensure(not prize.catch.prism.visible(c.grab(),profile),'仍在持物，停止返程')
        g=ct.fix(c,f)
        ensure(g.distance(f)<.45,'未在箱台站稳')
        if len(path)==1:
            ensure(math.dist((g.x,g.y),goal[:2])<1.7 and app.goal[lane.cell(app.a,g.x,g.y)],
                   '未核实返程入口')
            return
        ensure(leg['steps']<32 and stalls<2,'箱台返程受阻')
        action=app.step(f,path)
        ensure(action,'没有可用返程短步')
        key,sec=action
        angle=g.angle+45*prize.scout.KEYS.index(key)
        dx,dy=lane.direction(angle)
        ensure(lane.clear(app.a,app.valid,g.x,g.y,g.x+21*sec*dx,g.y+21*sec*dy,step_ok=prize.platform.lip),
               '箱台返程通路已变化')
        recheck(at,d)
        leg.update(last=[g.x,g.y],steps=leg['steps']+1,stalls=stalls,seconds=sec,heading=angle)
        ch.save_report(d)
        c.walk(key,sec)
        c.hold(.48)


def first(c,at,d):
    if 'grid_leg' not in d:
        if not fresh(d):return
        f=ct.fix(c,None)
        rows=choices(at,f,d['goal'],d.get('isolation'))
        if not rows:return
        m=at.db[rows[0]['grid']]
        pair,prior=prize.validate(at,m)
        recheck(at,d)
        ensure(not prior and not prize.catch.saved(m,pair[1]),'已有独立电网任务，保留其记录')
        d.update(target=pair[0].id,phase='寻路',
                 grid_leg=dict(grid=m.id,digest=marker(m,pair,d),stage='puzzle'))
        ch.save_report(d)
    m,pair,raw=validate(at,d,True)
    leg=d['grid_leg']
    box=pair[0]
    if leg['stage']=='puzzle':
        def guard(stage):
            recheck(at,d)
            if stage=='pickup':
                leg.update(pickup=d['ticket'])
                ch.save_report(d)
            if stage=='reserve':
                leg.update(issued=d['ticket'])
                ch.save_report(d)
        guard('start')
        prize.run(c,at,m,d['ticket'],travel=True,guard=guard)
        recheck(at,d)
        row=prize.read(m.id)
        ensure(prize.complete(m.id,d['ticket']) and row['issued']==leg.get('issued'),
               '未核实本批电网奖励')
        d.setdefault('receipts',{})[box.id]=row['reward']
        d.setdefault('receipt_tickets',{})[box.id]=row['issued']
        d['opened'].append(box.id)
        leg.update(settled=d['ticket'])
        if d['goal']>1:
            leg.update(stage='return',steps=0,stalls=0,last=row['last'])
            ch.save_report(d)
    if leg['stage']=='return':
        depart(c,at,d,pair)
        recheck(at,d)
    d['grid_result']=dict(grid=m.id,chest=box.id,issued=leg['issued'],pickup=leg['pickup'],
                          return_steps=leg.get('steps',0))
    d.pop('grid_leg')
    d.update(phase='达到目标' if len(d['opened'])==d['goal'] else '已确认',target='',stalls=0)
    ch.save_report(d)
