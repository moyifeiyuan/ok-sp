"""Opt-in chest hook transfer. A ground marker alone never grants a hook input."""
import math
import time

import numpy as np

import atlas_store as st
import chest_run as ch
import hook_map
import hook_step
from ash_flow import locator
from client import Stop
from growth import ensure
from landmark_memory import describe, same_view
from landmark_resume import LandmarkCache
from local_detour import LocalDetour
from vision import exploring, Page, words


def preflight():
    import collection
    state=collection.load('宝箱巡查')
    ensure(not collection.unresolved(st.progress(),collection.load('开箱记录'),state,collection.load('锁箱任务')),
           '存在未核验的开箱，未操作钩索')
    ensure((state.get('hook_leg') or {}).get('stage')!='issued','钩索转场证据不足，不重复按键')


def preview(at,ids,*,plan=None):
    import collection
    reason=''
    if plan is not None:reason=plan['blocked_reason']
    else:
        try:preflight()
        except Stop as exc:reason=str(exc)
    points=[at.db[k] for k in ids] if ids else at.db.values()
    import hook_scout
    rows={}
    views={}
    done=st.progress()
    for m in points:
        if m.id in done and done[m.id] in ch.FINAL:continue
        matches=hook_step.maps(m)
        if matches:
            if plan is not None and (not collection.hold.permitted(at,m,plan.get('isolation'))
                                     or not collection.options(at,[m],done)):continue
            rows[m.id]=sorted(matches)
            available=hook_scout.charts(m,matches)
            if available:views[m.id]={k:hook_scout.summary(r) for k,r in available.items()}
    return dict(routes=rows,viewpoints=views,blocked_reason=reason,verified=False,inputs=0)


def delta(a,b):return abs((a-b+180)%360-180)


def good(f):
    return (f.count>=14 and 0<=f.error<=.8 and 1.30<f.scale<1.44 and math.isfinite(f.angle)
            and 0<f.x<6144 and 0<f.y<4096)


def pair(c):
    a=c.grab()
    f=locator().fix(a)
    c.hold(.18)
    b=c.grab()
    g=locator().fix(b)
    ensure(good(f) and good(g) and f.distance(g)<.85 and delta(f.angle,g.angle)<2
           and not np.array_equal(a[:980],b[:980]),'钩索附近两帧画面或位置未核实')
    return a,b,f,g


def guard(at,m,d,*,issuing=False,ascent=False):
    import collection
    progress=st.progress()
    ascent=ascent or (d.get('hook_leg') or {}).get('kind')=='ascent'
    ensure(d.get('lifts' if ascent else 'hooks') is True and d.get('ticket') and d.get('target')==m.id and
           d.get('phase') in ('寻路','核对交互') and ch.budget(d)>0 and not d.get('pending')
           and m.id not in d['opened'] and not d.get('uncertain'),'没有本轮钩索巡查额度')
    if d.get('all_mode'):
        collection.recheck(at,d,m,issuing=issuing)
    else:
        ensure(not collection.unresolved(progress,collection.load('开箱记录'),collection.load('宝箱巡查'),
                                         collection.load('锁箱任务')),'存在未核验的开箱，未操作钩索')
    ensure(m.item=='chest_white' and m.walkable and not m.access and m.unlock_marker is False
           and progress.get(m.id) not in ch.FINAL and not collection.gate(at,m,progress),
           '宝箱状态或邻近机关条件变化')
    # The interaction radius must not include a second independently labelled chest.
    ensure(not any(p.id!=m.id and p.kind=='宝箱' and m.dist(p.x,p.y)<17 and p.floor==m.floor
                   for p in at.db.values()),'箱边存在其他宝箱，未自动切换高度')


def unopposed(a):
    if not exploring(a):return False
    q=Page(words(a,(700,340,1510,890),1.4))
    q.guard()
    return not any(w.score>=.6 and (len(w.s)>1 or w.s.upper()=='F') for w in q.items)


def match(a,b,f,g,key):
    o=hook_map.observe(a,b,f,g)
    if not o or o['suggested_setup']!=key:return None
    x,y=o['center']
    if not (560<=x<=1360 and 90<=y<=307):return None
    if not unopposed(a) or not unopposed(b):return None
    return o['center']


def land(surface,leg,before,previous,a,b,f,g):
    return confirm_landing(surface,leg,before,describe(previous),a,b,f,g)


def confirm_landing(surface,leg,before,pre,a,b,f,g):
    from prism_task import hook_at,profile,with_key
    target=leg['landing']
    ref=with_key(profile())
    for frame,p in ((a,f),(b,g)):
        ensure(good(p) and p.distance(before)>14 and delta(p.angle,before.angle)<8
               and math.dist((p.x,p.y),target[:2])<=2.4 and surface.safe(p.x,p.y),
               '没有落在预期钩点的连续支撑范围，禁止继续')
        ensure(not hook_at(frame,ref,region=(40,10,1878,951)),'钩索提示仍在，未确认登台')
    one,two=map(describe,(a,b))
    ensure(pre is not None and same_view(one,two) and not same_view(pre,one) and not same_view(pre,two),
           '登台前后地标没有可靠变化，禁止继续')


def can_finish(s,leg,angle,blocks):
    # Commit to a single policy only when the full approach passes the same clearance checks.
    for fine in (False,True):
        s.fine=fine
        if _simulate(s,leg,angle,blocks):return True
    return False


def _simulate(s,leg,angle,blocks):
    # Check slow and fast motion from the nominal landing, before sending any key.
    for speed in (11,15,18):
        f=hook_step.Fix(*leg['landing'][:2],angle,1.36,20,.3)
        if not s.safe(f.x,f.y):return False
        if any(math.hypot(b['x']-f.x,b['y']-f.y)<b.get('radius',11) for b in blocks):return False
        for _ in range(16):
            if s.distance(f)==0:break
            trial=s.step(f,blocks)
            if not trial:return False
            key,seconds,_=trial
            a=math.radians(f.angle+45*hook_step.KEYS.index(key))
            length=seconds*speed+.32
            f=hook_step.Fix(f.x+math.cos(a)*length,f.y+math.sin(a)*length,angle,1.36,20,.3)
        if s.distance(f)!=0:return False
    return True


def stage(c,m,d,s,f,frame):
    state=d['hook_leg']
    state.update(stage='walk',at=[f.x,f.y],angle=f.angle,fine=s.fine)
    ensure(s.safe(f.x,f.y),'离开钩索落点可行走范围')
    cache=LandmarkCache(st.WORLD,st.REV,c,'hook')
    nav=LocalDetour()
    nav.see(f,frame)
    snap=dict(nav.snapshot(f,m,time.time()),target=m.id,setup=state['setup'],source=state['source'],
              digest=state.get("digest",hook_step._DIGEST),steps=state['steps'],fine=s.fine)
    cache.save(nav,f,snap)
    state['memory']=snap
    if 'hook_road' in d:
        road=d.pop('hook_road')
        d['hook_street_result']=dict(target=m.id,setup=state['setup'],source=state['source'],
                                     steps=road['street_leg']['steps'],last=road['street_leg']['last'])
    d.update(last=[f.x,f.y])
    ch.checkpoint(d)


def restore(c,m,d,s):
    state=d['hook_leg']
    ensure(state.get('stage') in ('walk','near'),'上次钩索转场未经核实，不重复按键')
    snap=state.get('memory',{})
    ensure(snap.get('target')==m.id and snap.get('setup')==state['setup'] and
           snap.get('source')==state.get('source') and snap.get('digest')==state.get('digest',hook_step._DIGEST) and
           snap.get('steps')==state['steps'] and snap.get('goal')==[m.x,m.y] and snap.get('fine') is s.fine,
           '钩索断点与当前地图、目标或步骤不符')
    a,b,f,g=pair(c)
    cache=LandmarkCache(st.WORLD,st.REV,c,'hook')
    if 'roof_move' in state:
        resume_roof_step(c,m,d,s,cache,snap,a,b,f,g)
        return g,b
    ensure(all(s.safe(p.x,p.y) and math.dist(state['at'],(p.x,p.y))<1 and
               delta(state['angle'],p.angle)<3 for p in (f,g))
           and cache.matches(snap,f,a) and cache.matches(snap,g,b),
           '钩索断点地标已变化或过期，不重复上钩')
    return g,b

def resume_roof_step(c,m,d,s,cache,snap,a,b,f,g):
    # The protected visual reference belongs to the start of the interrupted stride.
    # Recompute its original command and verify both current poses against that sweep.
    import city_hook
    state=d['hook_leg']
    move=state['roof_move']
    road=d.get('hook_street_result') or {}
    ensure(state.get('stage')=='walk' and state['steps']<16 and len(state['stalled'])<2
           and road.get('target')==m.id==city_hook.TARGET and road.get('setup')==state['setup']==city_hook.KEY
           and road.get('source')==state['source'] and type(move) is dict and move.get('marker')==city_hook.marker()
           and move.get('steps')==state['steps'],'屋顶短步来源或序号变化')
    origin=hook_step.Fix(*state['at'],state['angle'],1.36,20,.3)
    plan=s.step(origin,ch.paths.failed(),state['stalled'])
    ensure(plan and list(plan)==move.get('plan') and s.safe(origin.x,origin.y)
           and all(s.safe(p.x,p.y) and delta(p.angle,origin.angle)<3 for p in (f,g))
           and cache.matches(snap,origin,a) and cache.matches(snap,origin,b),
           '屋顶路径或地标变化，未重放中断的短步')
    key,sec,limit=plan
    checked_step(s,origin,(f,g),key,limit)
    state.pop('roof_move')
    account_step(d,state,s,origin,g,key)
    stage(c,m,d,s,g,b)


def checked_step(s,p,positions,key,limit):
    phi=math.radians(p.angle+45*hook_step.KEYS.index(key))
    for after in positions:
        displacement=after.distance(p)
        proj=(after.x-p.x)*math.cos(phi)+(after.y-p.y)*math.sin(phi)
        ensure(displacement<=limit+.5 and delta(after.angle,p.angle)<5 and
               (displacement<.7 or proj>displacement*.65) and s.segment(p,after.x,after.y),
               '钩索短步运动与预计方向或地形不符，未继续')


def restore_watch(c,at,m,d,rows,f):
    import hook_scout as scout
    state=d['hook_watch']
    key=state['setup']
    guard(at,m,d)
    # A new session can start afresh after a pre-hook walk. Never release an interaction intent.
    if (state.get('target')==m.id and time.time()-state.get('at',0)>=300 and
            not d.get('hook_leg') and not d.get('pending')):
        d.setdefault('hook_observations',[]).append(d.pop('hook_watch'))
        d.update(phase='暂停',trail=[],leg=None)
        ch.checkpoint(d)
        raise Stop('观察位置已过期，旧短步已归档，下次从现场重新寻路')
    ensure(state.get('target')==m.id and state.get('digest')==scout._DIGEST and key in rows
           and 0<=time.time()-state.get('at',0)<300 and state.get('pid')==c.pid and state.get('hwnd')==c.hwnd
           and 0<=state['steps']<=12 and len(state['missed'])<=3 and len(state['stalled'])<=2,
           '钩索观察断点变化，暂停当前短线')
    origin=hook_step.Fix(*state['last'],state['angle'],1.36,20,.3)
    a,b,g,h=pair(c)
    ensure(g.distance(f)<.85 and h.distance(f)<.85 and good(f) and
           delta(h.angle,f.angle)<2 and unopposed(a) and unopposed(b),'观察位置的地标或交互发生变化')
    move=state.get('moving')
    if move:
        # A walk may finish after cancellation. Charge it once and replan from actual position.
        paths=ch.paths.failed()
        surface=scout.views(rows[key],key,origin.angle,state['missed'],paths)
        ensure(surface and surface.safe(origin.x,origin.y) and state['steps']<12 and
               move['key'] in hook_step.KEYS and 3<=move['limit']<=6.5,'短步记录或地形已变化')
        checked_step(surface,origin,(g,h),move['key'],move['limit'])
        state['steps']+=1
        d['steps']=d.get('steps',0)+1
        state['stalled']=[move['key']] if surface.distance(h)>surface.distance(origin)-.2 else []
    else:
        ensure(all(origin.distance(p)<1 and delta(origin.angle,p.angle)<3 for p in (g,h)),
               '钩索观察断点位置变化，暂停当前短线')
    state.update(moving=False,last=[h.x,h.y],angle=h.angle,at=time.time())
    ch.checkpoint(d)
    return h


def short_step(c,at,m,d,s,f,frame,state,*,watch=False):
    from field_runner import ready,profile
    ensure(profile().is_file() and not ready(c),'跑图角色变化，暂停本段')
    ensure(unopposed(frame),'出现交互或其他界面，未继续接近')
    blocks=ch.paths.failed()
    plan=s.step(f,blocks,state['stalled'])
    ensure(plan,'从当前位置没有保留足够余量的短步')
    key,sec,limit=plan
    phi=math.radians(f.angle+45*hook_step.KEYS.index(key))
    end=ch.point(f.x+limit*math.cos(phi),f.y+limit*math.sin(phi))
    from gate_route import near_panel
    ensure(not near_panel(f,end),'钩索短步穿过门洞，停止靠近')
    ch.check_gate(c,f,end,m,d)
    now=c.grab()
    p=locator().fix(now)
    ensure(good(p) and p.distance(f)<.65 and delta(p.angle,f.angle)<2 and
           s.step(p,blocks,state['stalled'])==plan and unopposed(now),'短步前位置、方向或交互提示变化')
    guard(at,m,d)
    if watch:
        state.update(moving=dict(key=key,limit=limit),last=[p.x,p.y],angle=p.angle,at=time.time())
        ch.checkpoint(d)
    elif d.get('hook_street_result') and state is d.get('hook_leg'):
        import city_hook
        state['roof_move']=dict(plan=list(plan),steps=state['steps'],marker=city_hook.marker())
        ch.checkpoint(d)
    c.walk(key,sec)
    _,b,g,h=pair(c)
    checked_step(s,p,(g,h),key,limit)
    state.pop('roof_move',None)
    account_step(d,state,s,f,h,key)
    return h,b


def account_step(d,state,s,f,h,key):
    state['steps']+=1
    d['steps']=d.get('steps',0)+1
    if s.distance(h)>s.distance(f)-.2:state['stalled'].append(key)
    else:state['stalled']=[]


def walk(c,at,m,d,s,f,frame):
    state=d['hook_leg']
    while True:
        guard(at,m,d)
        ensure(good(f) and s.safe(f.x,f.y),'当前位置不在已核对的落脚范围')
        if s.distance(f)==0:
            ensure(f.distance(m)<5,'箱边距离不一致')
            state.update(stage='near')
            ch.checkpoint(d)
            return f
        ensure(state['steps']<16 and len(state['stalled'])<2,'从钩点接近箱子时受阻，停止本段')
        h,b=short_step(c,at,m,d,s,f,frame,state)
        stage(c,m,d,s,h,b)
        f,frame=h,b


def resume(c,at,m,d):
    state=d['hook_leg']
    guard(at,m,d)
    ensure(state['target']==m.id and state['stage'] in ('walk','near'),
           '钩索转场没有连续落点证据，不重复按键')
    if state.get('kind')=='ascent':
        import chest_lift
        s=chest_lift.upper_map(m,state)
    else:
        row=hook_step.maps(m).get(state['setup'])
        ensure(row and state['digest']==hook_step._DIGEST,'落脚区域已更新，不复用旧路线')
        s=hook_step.Surface(row[1])
    ensure(type(state.get('fine')) is bool,'缺少可靠的钩索行走模式')
    s.fine=state['fine']
    f,b=restore(c,m,d,s)
    if state.get("kind")=="ascent":return chest_lift.finish(c,at,m,d,s,f,b)
    return walk(c,at,m,d,s,f,b)


def seek(c,at,m,d,choices,rows,f):
    """Take short, re-localised steps only on the current patch. transfer owns all hook inputs."""
    import hook_scout as scout
    state=d.get('hook_watch')
    if not rows and not state:return transfer(c,at,m,d,choices,f)
    if state:
        f=restore_watch(c,at,m,d,rows,f)
    else:
        arrived=transfer(c,at,m,d,choices,f)
        if arrived:return arrived
        if not good(f) or not 12<=f.distance(m)<=96:return None
    while True:
        guard(at,m,d)
        blocks=ch.paths.failed()
        if state and (len(state['missed'])>=3 or len(state['stalled'])>=2):break
        opts={} if not state else dict(key=state['setup'],missed=state['missed'],remaining=12-state['steps'])
        found=scout.select(f,m,choices,rows,blocks,**opts)
        if not found:
            if not state:return None
            break
        key,surface=found
        if state is None:
            state=dict(target=m.id,setup=key,digest=scout._DIGEST,steps=0,missed=[],stalled=[],
                       pid=c.pid,hwnd=c.hwnd)
            d['hook_watch']=state
            c.log(m.id+' 已进入钩点 '+key+' 的局部地面，寻找观察位置')
        a,b,g,h=pair(c)
        ensure(all(surface.safe(p.x,p.y) and p.distance(f)<.75 and delta(p.angle,f.angle)<2
                   for p in (g,h)),'钩索观察时定位变化，未继续移动')
        f=h
        state.update(last=[f.x,f.y],angle=f.angle,at=time.time())
        ch.checkpoint(d)
        landed=transfer(c,at,m,d,{key:choices[key]},f)
        if landed:return landed
        ensure(unopposed(a) and unopposed(b),'钩索观察区域有其他交互，未继续移动')
        if surface.distance(f)==0:
            state['missed'].append([f.x,f.y])
            ch.checkpoint(d)
            if len(state['missed'])>=3:break
            continue
        if state['steps']>=12 or len(state['stalled'])>=2:break
        ensure(ch.paths.failed()==blocks,'观察路线障碍变化，请重新定位')
        f,_=short_step(c,at,m,d,surface,f,b,state,watch=True)
        state.update(moving=False,last=[f.x,f.y],angle=f.angle,at=time.time())
        ch.checkpoint(d)
    d.setdefault('hook_observations',[]).append(d.pop('hook_watch'))
    ch.checkpoint(d)
    raise ch.Blocked('观察位置未见匹配的钩索或没有余量继续靠近，本段未按 F')


def transfer(c,at,m,d,choices,f):
    """Called during a chest walk, only after the normal chest task was explicitly enabled."""
    from field_runner import ready,profile
    from prism_task import hook_at,with_key,profile as hook_profile
    from vision import same_spot
    if not choices or not good(f) or f.distance(m)>64 or f.distance(m)<12:return None
    nearby={key for key,(leg,row) in choices.items()
            if 10<=math.dist(leg['aim'][:2],(f.x,f.y))<=32 and
               math.dist(leg['landing'][:2],(f.x,f.y))>16 and abs(hook_map.bearing(f,leg['aim']))<=55}
    if not nearby:return None
    ref=with_key(hook_profile())
    region=(40,10,1878,951)
    if not hook_at(c.grab(),ref,region=region):return None
    guard(at,m,d)
    ensure(not d.get('hook_leg') and profile().is_file() and not ready(c),'跑图角色或登台记录有变化')
    a,b,g,h=pair(c)
    ensure(h.distance(f)<1.2,'钩索起点发生变化')
    observed=hook_map.observe(a,b,g,h)
    ensure(observed and observed['suggested_setup'] in nearby,'没有唯一对应的钩索提示，停止靠近')
    key=observed['suggested_setup']
    leg,row=choices[key]
    s=hook_step.Surface(row)
    ensure(can_finish(s,leg,h.angle,ch.paths.failed()),'预计落点到箱边的步幅余量不足，未挂钩')
    if not unopposed(a) or not unopposed(b):raise Stop('钩索附近出现其他交互，未挂钩')
    j,k,p,q=pair(c)
    spot=match(j,k,p,q,key)
    ensure(spot and math.dist(spot,observed['center'])<3 and q.distance(h)<.8 and
           delta(q.angle,h.angle)<2,'钩索候选、方向或标识有变化')
    guard(at,m,d)
    watch=d.pop('hook_watch',None)
    if watch:d.setdefault('hook_observations',[]).append(watch)
    d['hook_leg']=dict(stage='issued',source=d['ticket'],target=m.id,setup=key,digest=hook_step._DIGEST,
                       start=[q.x,q.y],steps=0,stalled=[])
    ch.checkpoint(d)
    try:
        last=c.grab()
        fresh=locator().fix(last)
        pos=hook_at(last,ref,region=region)
        ensure(pos and math.dist((pos[0]+31,pos[1]+69),spot)<2 and
               same_spot(k,last,(pos[0]+34,pos[1]+14),33,14) and good(fresh) and
               fresh.distance(q)<.75 and delta(fresh.angle,q.angle)<2 and unopposed(last)
               and not np.array_equal(k[:980],last[:980]),'按键前钩索提示变化，未挂钩')
        guard(at,m,d,issuing=True)
    except Exception:
        # No input was attempted. Never clear this state once c.tap has started.
        d.pop('hook_leg')
        if watch:d['hook_watch']=d['hook_observations'].pop()
        ch.checkpoint(d)
        raise
    c.tap('F',.135)
    c.hold(4.1)
    a,b,g,h=pair(c)
    land(s,leg,fresh,last,a,b,g,h)
    stage(c,m,d,s,h,b)
    return walk(c,at,m,d,s,h,b)
