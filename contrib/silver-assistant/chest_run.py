"""Offline background chest route. Progress is committed only after a receipt."""
import json,time,math,re,os,zipfile,tempfile
from client import Stop,cv2,np
from atlas_store import WORLD as DATA,SIMPLE,mark,progress,write_json
from atlas_walk import remember
from atlas_cv import Fix
from ash_flow import reliable,step_over,return_to_field,attack
from vision import exploring,Page,words,same_spot,score
from growth import ensure
import chest_routes as paths
from atlas_guide import terrain,sort_penalty,pending_gate,bearings

STATE=DATA/'宝箱巡查.json'
FINAL={'已确认','操作待定','待核验'}
# Retain the original four offsets. Cover faster and delayed rewards, too.
RECEIPT_TIMES=(.45,1.05,1.75,2.4,3.1,3.9,4.55,5.2,5.85,6.5)

class Blocked(Exception):pass
class MissingPrompt(Blocked):pass
class PuzzleBlocked(Stop):pass
class Encounter(Stop):pass

def journal(isolation):
    return DATA/'跨区收集.json' if isolation else STATE

def save_report(d):
    write_json(journal(d.get('isolation')),d)

def checkpoint(report):
    if report.get('mode')=='walk':return write_json(DATA/'地面走位.json',report)
    if report.get('mode')=='material':
        from material_trip import FILE
        return write_json(DATA/FILE,report)
    if report.get('mode')=='river':
        from river_hunt import FILE
        return write_json(DATA/FILE,report)
    if report.get('mode')=='hunt':return write_json(DATA/'寻怪路线.json',report)
    write_json(DATA/'机关寻路.json' if report.get('mode')=='puzzle' else journal(report.get('isolation')),report)

def eligible(m):return m.walkable and m.item in SIMPLE
def supported(m,safes):
    if eligible(m):return True
    if safes and m.item=='chest_safe' and m.code:
        from safe_task import validate
        try:validate(m)
        except ValueError:return False
        return True
    return False

def pool(at,ids,safes=False,*,include_gated=False):
    if ids:return [at.db[k] for k in ids if supported(at.db[k],safes)]
    paired=[q for q in at.db.values() if q.item=='chest_safe' and q.walkable and q.code]
    # An ordinary marker close to a known combination lock may refer to the
    # same reward. Never count it twice or infer that it was already opened.
    return [m for m in at.db.values() if ground_candidate(m) and supported(m,safes)
        and (include_gated or m.unlock_marker is not True)
        and (not eligible(m) or all(q.dist(m.x,m.y)>=12 for q in paired))]

def validate(at,count,ids,safes=False):
    if type(safes)!=bool:raise ValueError('锁箱选项必须为布尔值')
    if type(count)!=int or not 1<=count<=293:raise ValueError('巡查数量须为 1 至 293')
    if type(ids)!=list or len(ids)>293 or any(type(k)!=str or k not in at.db or not supported(at.db[k],safes) for k in ids):
        raise ValueError('仅支持地面普通箱，启用锁箱后可加入有核实线索的游戏锁箱')
    if len(ids)!=len(set(ids)):raise ValueError('点位不能重复')

def hud(a):
    if exploring(a):return False
    q=Page(words(a,(1450,390,1917,1020),1.35))
    if q.any('确认','购买','使用道具','支付','进入历练','消耗','领奖','继续','领取','选项','点击'):return False
    return q.any('闪避','化解') and q.any('锁定','简化模式','对决','切换目标')
def position(c,old=None,*,walk_only=False,on_fix=None):
    a=c.grab()
    if not exploring(a):
        for _ in range(7):
            if exploring(a):break
            if hud(a):
                if walk_only:raise Encounter('寻路中遇敌，已停止。未攻击或触发机关')
                if old:paths.remember_encounter(old)
                combat(c)
                on_fix=None
                old=None
                break
            c.hold(.45)
            a=c.grab()
    f=reliable(c,old,on_fix=on_fix)
    if old:ensure(f.distance(old)<65,'位置跳变，暂停并保存进度')
    remember(f)
    return f

def combat(c,*,strict=False):
    c.log('遇敌，清理战斗后重定位')
    wait=0
    for n in range(135):
        a=c.grab()
        if exploring(a):
            c.hold(.7)
            if exploring(c.grab()):return
        if strict or n%3==0 or wait:
            if not hud(a):
                wait+=1
                ensure(wait<11,'战斗画面已改变，停止输出')
                c.hold(.35)
                continue
            wait=0
        attack(c,n)
    raise Stop('战斗时间过长，暂停巡查')

def point(x,y):return Fix(x,y,0,1,0,0)
STAIRS=[(3328,741),(3304,739),(3309,722),(3306,703),(3290,683),(3279,665),(3283,633),(3285,610)]
def church_grid(f,m):
    # A 3 m reading is possible on BOTH sides of the stone railing.
    # Approach the platform through its southern opening.
    if (m.id!='SP2283' or m.item!='explore_grid' or not m.walkable
            or m.dist(4968,612.8)>2 or not (4972<=f.x<=5120 and 585<=f.y<=720)):
        return []
    from dataclasses import replace
    bends=[]
    if f.x>5012:
        bends.append((5000,618))
    if f.x<4981 and f.y<619:
        bends.append((4983,619))
    if f.x>4982 or f.y<626:
        bends.append((4980,630))
    if not bends:return []
    return [replace(m,x=x,y=y) for x,y in bends]+[m]


def route(f,m):
    if getattr(m,'id',None)=='SP2283':
        custom=paths.saved(f,m)
        if custom:return custom
        approach=church_grid(f,m)
        if approach:return approach
    if f.distance(m)<20:return [m]
    custom=paths.saved(f,m)
    if custom:return custom
    # Reuse the stairway in reverse when leaving the terrace towards the east.
    if m.x>=3345 and f.x<=3318 and f.y<730:
        stair=STAIRS[::-1]
        dist,i=min((math.hypot(f.x-x,f.y-y),i) for i,(x,y) in enumerate(stair))
        if dist<=19 and i<len(stair)-1:
            return [point(*p) for p in stair[i:]]+[m]
    return [m]

class Collision(Exception):
    def __init__(self,f,goal,why):
        self.f=f
        self.goal=goal
        super().__init__(why)

def planned(f,m,blocks):
    if paths.leaving_park(f,m):return paths.park_exit(f,m,blocks)
    tram=paths.tram_approach(f,m,blocks)
    if tram is not None:return tram
    line=paths.plan(f,m,blocks)
    if line and getattr(m,'item',None) in SIMPLE:
        from npc_lanes import suggest
        alternative=suggest(f,m,line,blocks)
        if alternative:return alternative[1]
    if line or not eligible(m):return line
    # A collision on one face may cover the marker itself. A six-pixel
    # offset is only a place to look for the prompt, never proof of arrival.
    if not any(math.hypot(m.x-p['x'],m.y-p['y'])<18 for p in blocks):return []
    offsets=[point(m.x+6*math.cos(k*math.pi/4),m.y+6*math.sin(k*math.pi/4)) for k in range(8)]
    choices=[]
    for q in sorted(offsets,key=f.distance):
        if not (0<=q.x<6144 and 0<=q.y<4096):continue
        if any(math.hypot(q.x-p['x'],q.y-p['y'])<p.get('radius',11) for p in blocks):continue
        if f.distance(q)<50 and not paths.obstructed(f,[q],blocks):return [q]
        detour=paths.plan(f,q,blocks)
        if detour:choices.append(detour)
    return min(choices,key=lambda line:paths.length(f,line),default=[])

def grid_legs(f,anchors,blocks):
    """Join saved approaches locally. Never replace a stair entry with a roof shortcut."""
    result=[]
    for goal in anchors:
        gap=f.distance(goal)
        if gap>80 or paths.obstructed(f,[goal],blocks):
            detour=paths.plan(f,goal,blocks)
            if (not detour or detour[-1]!=goal or paths.obstructed(f,detour,blocks)
                    or paths.length(f,detour)>gap+48):return []
            result.extend(detour)
        else:result.append(goal)
        f=point(goal.x,goal.y)
    return result

def grid_retry(f,m,line,failed,blocks):
    index=next((i for i,p in enumerate(line) if p is failed),None)
    if index is None:return []
    remaining=[p for p in line[index:] if getattr(p,'id',None)==m.id]
    if not remaining or remaining[-1]!=m:return []
    return grid_legs(f,remaining,blocks)

def itinerary(f,m,blocks):
    line=route(f,m)
    if len(line)==1:
        if paths.leaving_park(f,m):return paths.park_exit(f,m,blocks)
        tram=paths.tram_approach(f,m,blocks)
        if tram is not None:return tram
    if getattr(m,'item',None)=='explore_grid' and len(line)>1 and all(getattr(p,'id',None)==m.id for p in line):
        return grid_legs(f,line,blocks)
    if paths.obstructed(f,line,blocks):return planned(f,m,blocks)
    # An approach might end before the target. Join long gaps using the grid.
    result=[]
    src=f
    for goal in line:
        if math.hypot(goal.x-src.x,goal.y-src.y)>80 or (len(line)==1 and f.distance(m)>50):
            segment=planned(src,goal,blocks) if goal==m else paths.plan(src,goal,blocks)
            if not segment:return []
            result.extend(segment)
        else:result.append(goal)
        src=goal
    return result

def continuing_side(report,f,m,blocks):
    # Only resume the unwalked suffix if the latest fix is still near the checkpoint.
    pts=report.get('remaining_side')
    if not pts or report.get('target')!=m.id or report.get('mode')=='puzzle':return []
    if not isinstance(pts,list) or len(pts)>24:return []
    if any(type(p)!=list or len(p)!=2 or any(type(v) not in (int,float) for v in p)
           or not (0<=p[0]<6144 and 0<=p[1]<4096) or m.dist(*p)>85 for p in pts):return []
    offset=report.get('alternate')=='绕过近处台阶'
    if m.dist(*pts[-1])>(5.1 if offset else 1) or f.distance(m)>85 or math.dist([f.x,f.y],pts[0])>58:return []
    line=[point(*p) for p in pts[:-1]]+[point(*pts[-1]) if offset else m]
    if paths.obstructed(f,line,blocks):return []
    return line

def remembered(f,m,report,blocks):
    import route_memory as memory
    if (report.get('mode')!='hunt' or report.get('target_reroutes') or
        f.count<16 or f.error>.8):return None,[]
    r=memory.find(DATA/'成功绕行.json',[f.x,f.y],[m.x,m.y])
    if not r:return None,[]
    via=memory.pivots([f.x,f.y],r)
    if not via:return None,[]
    line=[point(*p) for p in via]+[m]
    if paths.obstructed(f,line,blocks):return None,[]
    return r,line

class GateCollision(Collision):
    pass


def check_gate(c,f,goal,m,report,*,stalled=False):
    from gate_route import barrier,reason
    hit=barrier(c,f,goal,stalled=stalled)
    if hit:
        report.update(gate=hit,last=[f.x,f.y])
        checkpoint(report)
        if hit.get('center') and f.distance(m)>36 and report.get('mode')=='walk':
            raise GateCollision(f,goal,reason(hit))
        raise Blocked(reason(hit))


def travel(c,m,f,report,*,on_hook=None):
    import route_memory as memory
    blocks=paths.failed()
    report.pop('gate',None)
    hint,line=remembered(f,m,report,blocks)
    if hint:
        c.log('尝试同向走通过的绕行点，逐步重新定位')
        report['learned_routes']=report.get('learned_routes',0)+1
    if not line:line=continuing_side(report,f,m,blocks)
    if not line:
        report.pop('remaining_side',None)
        line=itinerary(f,m,blocks)
    for attempt in range(report.get('target_reroutes',0),3):
        if not line and on_hook:
            landed=on_hook(f)
            if landed:return landed
        if not line:raise Blocked('没有可避开已知障碍的地面路线')
        if report.get('mode')=='walk' and paths.length(f,line)>650:
            raise Blocked('规划路线超过单次地面走位范围')
        learn=report.get('mode')=='hunt' and attempt>0
        chain=[f] if learn else None
        try:
            if on_hook:return follow(c,m,f,report,line,precise=bool(hint),on_hook=on_hook)
            if chain is None:
                return follow(c,m,f,report,line,precise=True) if hint else follow(c,m,f,report,line)
            end=follow(c,m,f,report,line,record=chain)
            if all(p.count>=16 and p.error<=.8 for p in chain) and end.distance(m)<=5.6:
                memory.store(DATA/'成功绕行.json',[[p.x,p.y] for p in chain],[m.x,m.y])
            return end
        except Collision as e:
            if hint:
                memory.forget(DATA/'成功绕行.json',hint)
                hint=None
            report.pop('remaining_side',None)
            f=e.f
            report.pop('leg',None)
            if isinstance(e,GateCollision):
                # A moving gate only affects this walk. Never turn it into a permanent wall.
                x,y=report['gate']['center']
                blocks=blocks+[dict(x=x,y=y,radius=10)]
            else:
                blocks=paths.remember_wall(f,e.goal,m.id,target=m)
            report['collisions']=report.get('collisions',0)+1
            if attempt<2:
                report['target_reroutes']=attempt+1
                report['reroutes']=report.get('reroutes',0)+1
            checkpoint(report)
            if attempt==2:raise Blocked('两次改道后仍受阻，跳过该点') from e
            c.log(f'{m.id} {e}，已记下障碍，重新寻路 {attempt+1}/2')
            if (getattr(m,'item',None)=='explore_grid' and
                    any(getattr(p,'id',None)==m.id for p in line[:-1])):
                line=grid_retry(f,m,line,e.goal,blocks)
            else:line=planned(f,m,blocks)
    raise Blocked('超过绕行次数')

def log_step(report,f,nxt,k,seconds,action):
    # Opt-in per-map telemetry. No frames, account identifiers or input replay.
    root=DATA/'寻路训练'
    if not (root/'启用采样').is_file():return
    try:
        row=[report.get('target'),f.x,f.y,f.angle,nxt.x,nxt.y,k,round(seconds,3),action,
             f.count,nxt.count,round(f.error,2),round(nxt.error,2)]
        with (root/'steps.jsonl').open('a',encoding='utf8') as out:
            out.write(json.dumps(row,ensure_ascii=False)+'\n')
    except OSError:pass

def looping(trace):
    # Detect both repeated wall contact and A-B-A-B oscillations. A single
    # return after sidestepping is not enough evidence to abandon a route.
    if len(trace)<7:return False
    recent=trace[-7:]
    if all(math.dist(p,recent[0])<2.4 for p in recent):return True
    return (math.dist(recent[0],recent[-1])<3 and
            max(math.dist(p,recent[-1]) for p in recent)>5 and
            all(math.dist(a,b)<3 for a,b in zip(recent,recent[2:])))

def river_fix(c,f):
    if f.count>=13 and f.error<=.88:return f
    # A mostly watery minimap often has too few features at the global scale.
    from ash_flow import near_map,locator
    local=near_map(round(f.x/120)*120,round(f.y/120)*120)
    first=f
    for attempt in range(2):
        c.hold(.28)
        if attempt:
            ensure(exploring(c.grab()),'河岸复核时离开探索画面')
            f=locator().stable(c)
            ensure(f.distance(first)<3,'静止复核时位置跳变')
        g=local.stable(c)
        if (g.distance(f)<=2.8 and abs((g.angle-f.angle+180)%360-180)<3
                and abs(g.scale-f.scale)<.025 and g.count>=16 and g.error<=.88):
            c.log(f'河岸复核 {f.count}→{g.count} 个匹配点，误差 {g.distance(f):.1f}')
            return g
        c.log(f'河岸复核差异 {g.distance(f):.2f}，比例差 {abs(g.scale-f.scale):.3f}，局部匹配 {g.count}')
    raise Stop('河岸局部和全图定位未能同时确认')

def passed_corner(f,goal,nxt):
    # A turn onto the next verified street counts only inside that street's corridor.
    if nxt is None or f.count<18 or f.error>.8 or f.distance(goal)>12:return False
    dx,dy=nxt[0]-goal.x,nxt[1]-goal.y
    length=math.hypot(dx,dy)
    if not 15<=length<=45:return False
    x,y=f.x-goal.x,f.y-goal.y
    return (x*dx+y*dy)/length>=4.5 and abs(x*dy-y*dx)/length<=4.5

def material_limit(report):
    if not (report.get('transit') and report.get('street_reached')):return 64
    from material_transit import MILESTONES
    stage=report.get('road_stage',0)
    if type(stage)!=int or not 0<=stage<=len(MILESTONES):stage=0
    return 96+24*stage


def follow(c,m,f,report,line,*,record=None,precise=False,next_street=None,on_hook=None,street_surface=None):
    keys=['D','SD','S','SA','A','WA','W','WD']
    from local_detour import LocalDetour
    for idx,goal in enumerate(line):
        detour=LocalDetour()
        if report.get('remaining_side'):
            report['remaining_side']=[[p.x,p.y] for p in line[idx:]]
            checkpoint(report)
        last=goal==m
        offset_goal=not last and idx==len(line)-1 and m.dist(goal.x,goal.y)<=6.1
        best=f.distance(goal)
        misses=0
        stalled=False
        trail=report.get('trail',[]) if report.get('leg')==[goal.x,goal.y] else []
        report['leg']=[goal.x,goal.y]
        if trail and math.dist(trail[-1],[f.x,f.y])>5:trail=[]
        ordinary=(not precise and not offset_goal and report.get('mode') not in ('river','puzzle')
                  and not report.get('remaining_side'))
        memory=report.pop('local_detour',None)
        cache=None
        if ordinary and (last or (goal.x,goal.y) not in paths.TIGHT_BENDS):
            from atlas_store import REV
            from landmark_resume import LandmarkCache
            cache=LandmarkCache(DATA,REV,c,report.get('mode','chest'))
            if isinstance(memory,dict) and memory.get('target')==m.id:
                if memory.get('visual') is True and cache.scope and memory.get('goal')==[goal.x,goal.y]:
                    # Use a fresh two-frame fix, never a thumbnail from the old run.
                    f=position(c,f,walk_only=True,on_fix=detour.see)
                    best=f.distance(goal)
                    status=cache.resume(detour,f,goal,m.id,memory,time.time())
                    if status=='aligned':
                        c.log('已复核断点画面，恢复近期绕障方向')
                    elif status=='landmarks':
                        c.log('仅载入候选地标，重新辨认后再用')
                    if status!='aligned':trail=[]
                elif 'visual' in memory:trail=[]
                elif trail and detour.restore(memory,f,goal,time.time()):
                    c.log('已按当前位置恢复近期绕障方向')
        for i in range(60):
            if report.get('mode')=='river':
                f=river_fix(c,f)
                ensure(report['steps']<240,'河岸巡猎步数超限')
                ensure(f.distance(goal)<56,'偏离正在行走的河岸路段')
                if last and not precise and passed_corner(f,goal,next_street):
                    c.log('已转入下一段直街，不回头追路口坐标')
                    break
            d=f.distance(goal)
            gate=not last and (goal.x,goal.y) in paths.TIGHT_BENDS
            # Check the actual segment before accepting a nearby prompt or the waypoint radius.
            if getattr(m,'item',None) in SIMPLE|{'explore_doorlock'}:
                check_gate(c,f,goal,m,report,stalled=stalled)
                if offset_goal and f.distance(m)<=12:check_gate(c,f,m,m,report)
            if street_surface is not None and street_surface.safe(f.x,f.y):return f
            if on_hook:
                landed=on_hook(f)
                if landed:return landed
            # A railing can separate the character and the grid centre.
            # Hand off to the two-frame objective check within its 7px range.
            if last and report.get('mode')=='puzzle' and m.item=='explore_grid' and d<=7:break
            # The last ordinary tolerance may leave us outside the measured patch.
            street_end=street_surface is not None and idx==len(line)-1
            if d<=(1.2 if street_end else 3.5 if gate or offset_goal or precise or report.get('alternate')=='绕过近处台阶' else 5.6 if last or getattr(m,'item',None)=='explore_grid' else 4.5 if 3299<goal.x<3313 else 9):break
            if (last or offset_goal) and f.distance(m)<11.5 and eligible(m) and prompt(c.grab(),m):return f
            if looping(trail):raise Collision(f,goal,'连续停滞或往返，停止重复尝试')
            from field_runner import ready
            if ready(c):
                if detour.views is not None:detour.views.clear()
                f=position(c,f,walk_only=True)
                continue
            if report.get('mode')=='walk' and report['steps']>=64:
                raise Blocked('单次地面走位超过步数上限')
            if report.get('mode')=='material' and report['steps']>=material_limit(report):
                raise Blocked('材料路线超过步数上限')
            gap=f.distance(m)
            if 14<=gap<=55:report['approach']=[f.x,f.y]
            if last and d<12 and any(p==[round(f.x),round(f.y)] for p in trail[-4:-1]) and misses>=2:
                raise Blocked('在目标附近重复绕圈，可能存在楼层差')
            k=f.direction(goal)
            sec=max(.095,min(1.12,(d-2.8)/18))
            if misses:
                if street_surface is not None:raise Collision(f,goal,'升跃入口受阻，停止普通走位')
                if misses>8:raise Collision(f,goal,'跳跃与左右绕行未能通过')
                offset=[0,0,2,1,0,-2,-2,-1,0][misses]
                if d<16 and misses>=3:raise Collision(f,goal,'近处高差或障碍')
                k=keys[(keys.index(k)+offset)%8]
                sec=.74 if offset else min(sec,.77)
            # Only replace blind sidesteps on ordinary ground. Scripted approaches
            # and precise stops retain their original movement contracts.
            alternative=None
            if ordinary and not gate and d>=16 and (misses>=2 or detour.wall or detour.revisit(f)):
                blocks=paths.failed()
                def allowed(a,b):
                    return (0<=b[0]<6144 and 0<=b[1]<4096 and
                            not paths.obstructed(point(*a),[point(*b)],blocks))
                alternative=detour.choose(f,goal,allowed)
                if alternative=='':
                    raise Collision(f,goal,'局部通道均受阻，重新规划')
                if alternative:
                    import nav_observe
                    if detour.cautions(f) and nav_observe.enabled():
                        preview=detour.choose(f,goal,allowed,preview_caution=True)
                        if preview and preview!=alternative:
                            c.log(f'受阻方向对照，原计划 {alternative}，离线候选 {preview}，保留原计划')
                    k,sec=alternative,.30
                    if detour.revisit(f):c.log('回到旧位置，结合地标和实际位移重新比较出口' if detour.views is not None else '绕行后回到旧位置，重新比较出口')
                    c.log(f'按近期实际位移选择绕行方向 {k}')
            # A low ledge at the last few pixels needs one jump too.
            near_lip=last and eligible(m) and 7<=d<=14 and not report.get('lip_jump')
            desc='短跳' if not alternative and misses==1 and (d>14 or near_lip) else '绕行' if misses else '前进'
            c.log(f'{m.id} {f.x:.0f},{f.y:.0f} → {goal.x:.0f},{goal.y:.0f}  {desc} {k} 剩 {d:.0f}')
            old=f
            if on_hook and desc=='前进' and not alternative and report.get('hooks') is True:
                import hook_scout
                sec=hook_scout.intercept(f,m,k,sec,paths.failed())
            if desc=='短跳' and report.get('jump_unavailable'):desc='绕行'
            import nav_observe
            sample=nav_observe.before(c,f,k,sec,desc)
            if desc=='短跳':
                if near_lip:
                    report['lip_jump']=True
                    checkpoint(report)
                step_over(c,k)
            else:c.walk(k,sec)
            walking=street_surface is not None or report.get('mode') in ('puzzle','hunt','river','material','walk')
            if ordinary and not gate:
                f=position(c,f,walk_only=walking,on_fix=detour.see)
            else:
                if detour.views is not None:detour.views.clear()
                f=position(c,f,walk_only=True) if walking else position(c,f)
            nav_observe.finish(sample,f)
            stalled=desc=='前进' and sec>=.18 and old.distance(f)<1.25
            if desc!="短跳":detour.observe(old,f,k)
            else:
                detour.recent_stops.clear()
                if detour.views is not None:detour.views.after_jump(old,f)
            if desc=='短跳' and f.distance(old)<2:
                info=Page(words(c.grab(),(640,90,1280,223),1.65))
                if info.any('当前角色无法完成操作'):
                    report['jump_unavailable']=True
                    c.log('当前角色无法翻越，本轮不再尝试跳跃')
            if record is not None:record.append(f)
            log_step(report,old,f,k,sec if desc!='短跳' else .96,desc)
            report['steps']=report.get('steps',0)+1
            nd=f.distance(goal)
            trail.append([round(f.x),round(f.y)])
            if nd<best-1.25:
                misses=0
                best=nd
            else:misses+=1
            report['last']=[f.x,f.y]
            report['trail']=trail[-12:]
            if ordinary and not gate and (detour.hits or detour.trail):
                report['local_detour']=dict(detour.snapshot(f,goal,time.time()),target=m.id)
                if cache is not None and detour.views is not None:
                    cache.save(detour,f,report['local_detour'])
            else:
                report.pop('local_detour',None)
            checkpoint(report)
        else:raise Blocked('本段超过最大步数')
    return f
def prompt(a,m,zoom=1.6):
    if not exploring(a):return
    return read_prompt(a[410:742,895:1470],m,zoom)
def read_prompt(crop,m,zoom):
    if not eligible(m):return
    found=key_prompt(crop,('开启宝箱','打开宝箱','开启'+m.name,'打开'+m.name),zoom)
    if not found and m.id=='SP1874' and m.dist(2295,649)<2 and progress().get('SP3558')=='已确认':
        from safe_task import paired
        return paired(crop,zoom,opened=True)
    return found

def key_prompt(crop,labels,zoom,*,allow_distance=False):
    from client import ROOT
    q=Page(words(crop,(0,0,575,332),zoom))
    q.guard()
    def label(w):
        return re.sub(r'[0-9]{1,4}m$','',w.s) if allow_distance else w.s
    candidates=[w for w in q.items if label(w) in labels and w.score>=.7]
    if len(candidates)!=1 or len([w for w in q.items if len(w.s)>1])!=1:return
    target=candidates[0]
    if not (165<=target.x<=270 and 46<=target.y<=266):return
    with np.load(ROOT/'chest_key.npz',allow_pickle=False) as t:
        if score(crop[target.y-24:target.y+24,19:84],t['key'])<.84:return
        if target.s=='开启宝箱' and score(crop[target.y-20:target.y+20,147:277],t['label'])<.78:return
    return label(target),(target.x+895,target.y+410)
def estimates(at,options,done,f,*,ordered=False):
    """Rank a bounded shortlist by walking cost, keeping explicit IDs in order."""
    blocks=paths.failed()
    result=[]
    for m in options[:8]:
        line=itinerary(f,m,blocks)
        penalty=(400 if done.get(m.id)=='受阻' else 0)+sort_penalty(at,m,done)
        row=dict(id=m.id,distance=round(f.distance(m),1),penalty=penalty,
                 length=None,score=None,next=None)
        if line:
            length=paths.length(f,line)
            grid=paths.cost_grid()
            effort=sum(paths.segment_cost(a,b,grid) for a,b in zip([f]+line,line))
            if math.isfinite(effort):
                score=length+.12*(effort-length)+penalty
                row.update(length=round(length,1),score=round(score,1),next=list(paths.xy(line[0])))
        result.append(row)
    if not ordered:
        result.sort(key=lambda r:r['score'] if r['score'] is not None else math.inf)
    return result

def choose_target(at,options,done,f,d):
    if d.get('phase') in ('寻路','核对交互'):
        target=next((m for m in options if m.id==d.get('target')),None)
        if target:return target
    if d['ids']:return options[0]
    for start in range(0,len(options),8):
        rows=estimates(at,options[start:start+8],done,f)
        if rows[0]['score'] is not None:
            d['routes']=rows
            return at.db[rows[0]['id']]
    return None

def ground_candidate(m):
    return getattr(m,'access','') in ('','steps')

def candidates(at,ids,done,f,safes=False):
    result=[m for m in pool(at,ids,safes) if done.get(m.id) not in FINAL and m.dist(f.x,f.y)<=720]
    if not ids:
        import felix_route
        if not felix_route.calibrated():result=[m for m in result if m.id!=felix_route.ID]
        result.sort(key=lambda m:m.dist(f.x,f.y)+(400 if done.get(m.id)=='受阻' else 0)+sort_penalty(at,m,done))
    return result
def resume_report(at,count,ids,ticket,safes=False,*,all_mode=False,hooks=False,lifts=False,isolation=None):
    path=journal(isolation)
    d=json.loads(path.read_text('utf8')) if path.exists() else {}
    if 'grid_leg' in d and not all_mode:raise Stop('电网收集尚未结束，保留断点')
    if 'hook_road' in d and not (all_mode and hooks):raise Stop('街道挂钩尚未结束，保留原巡查')
    if 'street_leg' in d and not all_mode:raise Stop('街道收集尚未结束，保留断点')
    if isolation is not None:
        import collection
        ensure(isolation and all_mode is True and not ids and safes is False and collection.hold.token(ticket),
               '跨区收集仅限自动选择基础箱')
        collection.guard(count,safes,at=at,expected=isolation,hooks=hooks,lifts=lifts)
        if d.get('phase') in collection.hold.CLOSED:
            ensure(d['ticket']!=ticket,'本批已经结束，不重复执行')
            d={}
    else:
        ensure('isolation' not in d,'原巡查记录混入跨区任务，保留原文件')
    if d.get('hook_watch'):
        ensure(hooks and d.get('hooks') is True and d.get('ids')==ids and d.get('goal')==count
               and d.get('safes',False)==safes and d.get('all_mode',False)==all_mode
               and d['hook_watch'].get('target')==d.get('target') and not d.get('hook_leg')
               and d.get('phase')=='寻路','存在未完成的钩索观察短线，保留原参数')
    if d.get('hook_leg'):
        kind=d['hook_leg'].get('kind')
        allowed=lifts and d.get('lifts') is True if kind=='ascent' else hooks and d.get('hooks') is True
        ensure(allowed and d.get('ids')==ids and d.get('goal')==count
               and d.get('safes',False)==safes and d.get('all_mode',False)==all_mode
               and d['hook_leg'].get('target')==d.get('target'),'钩索短线尚未结束，保留原巡查参数')
        ensure(d['hook_leg'].get('stage') in ('walk','near'),'上次钩索转场尚未核实，不重复挂钩')
    # A new count/selection must not silently bypass an unresolved prior press.
    states=progress()
    unresolved=[k for k in d.get('uncertain',[]) if states.get(k) in ('操作待定','待核验')]
    if unresolved:
        raise Stop('请先核验上次开箱 '+unresolved[0])
    resolving=bool(d.get('pending'))
    if resolving:
        key=d['pending']
        ensure(key in at.db and (eligible(at.db[key]) or (d.get('safes') is True and at.db[key].item=='chest_safe')),'待核验的目标编号无效')
        m=at.db[key]
        state=progress().get(key)
        if m.item=='chest_safe' and state=='已确认':
            settle_safe(m,d)
        elif state=='已确认':
            if all_mode:
                import collection
                row=collection.load('开箱记录').get(key)
                ensure(collection.linked({key:row},key,d),'未核实上次开箱凭据')
                d.setdefault('receipts',{})[key]=collection.reward(row)
                d.setdefault('receipt_tickets',{})[key]=d['ticket']
            if key not in d['opened']:d['opened'].append(key)
            d['pending']=None
        elif state in ('操作待定','待核验'):
            if m.item=='chest_safe' or not replay(m,d):
                mark(key,'待核验')
                d['skipped'][key]='缺少稳定回执，不重试'
                d.setdefault('uncertain',[]).append(key)
                d['pending']=None
                d['phase']='待核验'
                save_report(d)
                return d
        else:
            d['pending']=None
        save_report(d)
    if d.get('street_leg') and d['street_leg']['target'] in d.get('opened',[]):d.pop('street_leg')
    if d.get('hook_leg') and d['hook_leg']['target'] in d.get('opened',[]):
        d.setdefault('hook_history',[]).append(d.pop('hook_leg'))
    resume=d.get('all_mode',False)==all_mode and d.get('safes',False)==safes and d.get('goal')==count and d.get('ids')==ids and (resolving or d.get('phase') in ('寻路','核对交互','核对奖励','已确认','暂停'))
    if not resume and d.get('ticket')!=ticket:
        d=dict(goal=count,ids=ids,safes=safes,opened=[],skipped={},phase='找箱',target='',uncertain=[],reroutes=0)
    d['ticket']=ticket
    if lifts:d['lifts']=True
    else:d.pop('lifts',None)
    if hooks:d['hooks']=True
    else:d.pop('hooks',None)
    if all_mode:d['all_mode']=True
    if isolation:d['isolation']=isolation
    d.setdefault('uncertain',[])
    save_report(d)
    return d

def receipt_frames(m,ticket):
    if not ticket or not re.fullmatch('[a-zA-Z0-9_-]{1,48}',m.id):return []
    file=DATA/'开箱凭据'/(m.id+'.npz')
    if not file.is_file() or file.resolve()!=file:return []
    try:
        with file.open('rb') as src,np.load(src,allow_pickle=False) as z:
            if not isinstance(z,np.lib.npyio.NpzFile) or set(z.files)!={'ticket','right','prompt'}:return []
            if str(z['ticket'])!=ticket or z['ticket'].ndim!=0:return []
            right,prompt_crop=z['right'],z['prompt']
    except (OSError,EOFError,ValueError,KeyError,TypeError,zipfile.BadZipFile):
        return []
    count=right.shape[0] if right.ndim==4 else 0
    if count not in (4,len(RECEIPT_TIMES)) or right.dtype!=np.uint8 or prompt_crop.dtype!=np.uint8:return []
    if right.shape!=(count,545,377,3) or prompt_crop.shape!=(count,332,575,3):return []
    frames=[]
    for a,b in zip(right,prompt_crop):
        frame=np.zeros((1080,1920,3),np.uint8)
        frame[263:808,1540:1917]=a
        frame[410:742,895:1470]=b
        frames.append(frame)
    return frames

def journal_proof(frames,d):
    if not d.get('street_leg'):return proof(frames)
    # A repeated capture is not a second observation of reward amounts.
    unique=[]
    for a in frames:
        if not any(np.array_equal(a[263:808,1540:1917],b[263:808,1540:1917]) for b in unique):
            unique.append(a)
    return proof(unique) if len(unique)>=2 else None


def replay(m,d):
    frames=receipt_frames(m,d['ticket'])
    if not frames:return False
    evidence=journal_proof(frames,d)
    if not evidence or read_prompt(frames[-1][410:742,895:1470],m,1.6):return False
    save_evidence(m,d,evidence)
    return True

def audit(m,cancel):
    """Inspect local evidence only. Never change pending state, including on a match."""
    state=json.loads(STATE.read_text('utf8')) if STATE.is_file() else {}
    other=journal(True)
    if other.is_file():
        batch=json.loads(other.read_text('utf8'))
        if batch.get('pending')==m.id or m.id in batch.get('uncertain',[]):state=batch
    log=DATA/'开箱记录.json'
    old=json.loads(log.read_text('utf8')) if log.is_file() else {}
    linked=state.get('pending')==m.id or m.id in state.get('uncertain',[])
    ticket=state.get('ticket') if linked else old.get(m.id,{}).get('ticket')
    frames=receipt_frames(m,ticket)
    data=dict(id=m.id,read_only=True,linked=bool(frames),frames=len(frames),quantity_frames=0,
              stage='待核验',recorded=m.id in old,progress=progress().get(m.id),reward={})
    if not frames:
        return dict(data,result='缺少与目标及原任务匹配的完整裁图')
    rows=[]
    for a in frames:
        if cancel.is_set():raise Stop('任务已取消')
        rows.append(toast(a))
    data['quantity_frames']=sum(any(k in row for k in ('晶体','盎司','声望')) for row in rows)
    from oksp_receipt import cross_check
    data['oksp']=cross_check(frames,rows,cancel)
    if data['oksp']['conflict']:
        return dict(data,result='奖励数量有冲突，保留待核验')
    evidence=consistent(rows)
    if not evidence:
        why='没有读到奖励数量' if not data['quantity_frames'] else '缺少同批次两帧一致的奖励数量，或存在矛盾'
        return dict(data,result=why)
    if read_prompt(frames[-1][410:742,895:1470],m,1.6):
        return dict(data,result='最后一帧仍有开箱提示')
    if m.id in old and not matches(old[m.id],ticket,evidence):
        return dict(data,result='与原开箱记录不一致')
    return dict(data,stage='结束',result='双帧回放通过，未更改开箱进度',reward=evidence)

def matches(row,ticket,evidence):
    return (row.get('ticket')==ticket and
            {k:row[k] for k in ('晶体','盎司','声望') if k in row}==evidence)

def budget(d):
    return d['goal']-len(d['opened'])-len(d.get('uncertain',[]))
def settle_safe(m,d):
    log=DATA/'开箱记录.json'
    receipts=json.loads(log.read_text('utf8')) if log.is_file() else {}
    row=receipts.get(m.id,{})
    evidence={k:v for k,v in row.items() if type(v)==int and v>0 and k!='at'}
    ensure(d.get('pending')==m.id and progress().get(m.id)=='已确认' and
           row.get('ticket')==d.get('ticket') and len(evidence)>=2,'锁箱奖励与本轮操作不匹配')
    if m.id not in d['opened']:d['opened'].append(m.id)
    if m.id=='SP3556' and len(d['opened'])<d['goal'] and (DATA/'仓库出口.npz').is_file():
        d['return_room']=[m.id,d['ticket']]
    if m.id=='SP3259' and len(d['opened'])<d['goal']:
        import felix_route
        state=felix_route.state()
        if state.get('ticket')==d['ticket'] and state.get('stage')=='已到走廊':
            d['corridor_job']=d['ticket']
        else:
            d['corridor_unknown']=True
    if m.id=='SP3558' and len(d['opened'])<d['goal']:
        import loft_task
        state=loft_task.read()
        if state.get('ticket')==d['ticket'] and state.get('phase')=='已入阁楼':
            d['loft_job']=d['ticket']
    d.setdefault('receipts',{})[m.id]=evidence
    if d.get('all_mode'):d.setdefault('receipt_tickets',{})[m.id]=d['ticket']
    d.update(pending=None,phase='达到目标' if len(d['opened'])>=d['goal'] else '已确认')
    save_report(d)

def collect_safe(c,at,m,d):
    import safe_task
    def before():
        ensure(budget(d)>0 and not d.get('pending'),'巡查额度不足或存在待核验交互')
        d.update(phase='核对奖励',pending=m.id,pending_at=time.time())
        save_report(d)
    try:safe_task.run(c,at,m,d['ticket'],before=before)
    except PuzzleBlocked as e:
        if d.get('pending'):raise
        raise Blocked(str(e)) from e
    if not d.get('pending'):raise Blocked('未核实唯一锁箱提示')
    settle_safe(m,d)

def resume_position(c,at,d):
    import indoor_lock
    if d.get('corridor_unknown'):raise Stop('走廊锁箱已核实，缺少同一任务的入口记录，暂停后续移动')
    if d.get('corridor_job'):
        import felix_route
        ensure(felix_route.ID in d['opened'] and d.get('safes'),'本轮未确认走廊锁箱')
        f=felix_route.leave(c,d['corridor_job'])
        d.pop('corridor_job')
        d.update(last=[f.x,f.y])
        save_report(d)
        return f
    if d.get('return_room'):
        ident,job=d['return_room']
        ensure(ident in d['opened'] and d.get('safes') and ident=='SP3556','仓库出口记录没有对应的开箱')
        f=indoor_lock.leave(c,at.db[ident],job)
        d.pop('return_room')
        d.update(last=[f.x,f.y])
        save_report(d)
        return f
    if d.get('loft_job'):
        import loft_task
        ensure('SP3558' in d['opened'] and d.get('safes'),'本轮未确认阁楼锁箱')
        companion=at.db.get('SP1874')
        f=position(c,walk_only=True)
        if not d['ids'] and companion and companion.unlock_marker is True:companion=None
        if d.get('all_mode') and companion:
            import collection
            if not collection.options(at,[companion],progress()):companion=None
        if (not d['ids'] or 'SP1874' in d['ids']) and companion and eligible(companion) and (
                companion.id not in d['skipped'] and progress().get(companion.id) not in FINAL and
                f.distance(companion)<11.5 and prompt(c.grab(),companion)):
            ensure(budget(d)>0,'巡查额度已满')
            d.update(target=companion.id,phase='核对交互',last=[f.x,f.y])
            save_report(d)
            try:verify_chest(c,companion,f,d)
            except MissingPrompt:d['skipped'][companion.id]='相邻普通箱提示变化'
            if not budget(d):return f
            f=position(c,walk_only=True)
        f=loft_task.leave(c,f,d['loft_job'])
        d.pop('loft_job')
        d.update(last=[f.x,f.y])
        save_report(d)
        return f
    return position(c)

def collect(c,at,count,ids,ticket,*,safes=False,all_mode=False,hooks=False,lifts=False,isolation=None,streets=False,grids=False):
    ensure(type(streets) is bool and (not streets or all_mode and not safes and not ids),'街道收集仅支持自动巡宝')
    ensure(type(grids) is bool and (not grids or streets),'电网收集需要街道模式')
    if streets:import city_chest
    import collection
    validate(at,count,ids,safes)
    ensure(type(hooks) is bool,'钩索选项必须为布尔值')
    ensure(isolation is None or (isolation and all_mode and not safes and not ids),'跨区收集参数冲突')
    ensure(type(lifts) is bool,'升跃选项必须为布尔值')
    if lifts:import chest_lift
    if hooks or lifts:
        import chest_hook,hook_step
        if not all_mode:chest_hook.preflight()
    def check():
        if all_mode:
            ensure(not ids,'自动收集不接受指定路线')
            collection.guard(count,safes,at=at,expected=isolation,hooks=hooks,lifts=lifts,streets=streets,grids=grids)
        else:
            collection.hold.validate(collection.load(collection.hold.NAME),None,count)
    check()
    if isolation:
        collection.hold.verify_anchor(at,isolation,c.cancel)
        check()
    c.begin()
    check()
    if isolation and not (grids and collection.load(collection.hold.NAME).get('grid_leg')):
        frame=c.grab()
        ensure(exploring(frame) and not icon_rows(frame),'须处于探索界面且没有其他奖励提示，未跨区移动')
    d=resume_report(at,count,ids,ticket,safes,all_mode=all_mode,hooks=hooks,lifts=lifts,isolation=isolation)
    if d.get('phase')=='待核验':raise Stop('上次开箱回执不明确，未继续巡查')
    if grids and budget(d)>0:
        import grid_batch
        grid_batch.first(c,at,d)
    if budget(d)>0 and (streets or isolation or d.get('hook_watch')) and not d.get('hook_leg'):
        f=position(c,walk_only=True)
    elif budget(d)>0 and d.get('hook_leg'):
        ensure(d.get('phase') in ('寻路','核对交互') and d.get('target') in at.db,
               '钩索断点阶段不一致')
        f=position(c,walk_only=True)
    elif budget(d)>0:
        if not exploring(c.grab()):
            if hud(c.grab()):combat(c)
            else:return_to_field(c)
        try:f=resume_position(c,at,d)
        except Stop as exc:
            import indoor_lock
            m=at.db.get(d.get('target'))
            if (str(exc)!=indoor_lock.NO_FIX or d.get('phase')!='寻路' or not safes or not m or
                d.get('pending') or not indoor_lock.entry(m) or progress().get(m.id) in FINAL):raise
            collect_safe(c,at,m,d)
            if budget(d)>0:f=resume_position(c,at,d)
    verification={'at':at} if isolation or streets else {}
    for _ in range(len(at.db)):
        if budget(d)<=0:break
        if d.get('stalls',0)>=4:
            c.log('连续四个点位受阻，停止扩大搜索范围')
            break
        done=progress()
        options=[m for m in candidates(at,ids,done,f,safes) if m.id not in d['skipped'] and m.id not in d['opened']]
        if all_mode:
            collection.recheck(at,d)
            options=[m for m in collection.options(at,options,done) if collection.hold.permitted(at,m,isolation)]
        if d.get('hook_leg') or d.get('hook_watch'):
            ensure(any(v.id==d['target'] for v in options),'钩索目标不再符合要求，保留记录')
        m=None
        if streets and hooks and not grids:
            import city_hook
            m=city_hook.select(at,f,d)
        if streets and not m:m=city_chest.select(at,f,d)
        if not m:
            if not options:break
            m=choose_target(at,options,done,f,d)
        if m is None:
            c.log('附近没有可避开受阻路段的路线，保留目标下次再试')
            break
        if d.get('target')!=m.id:
            d.pop('remaining_side',None)
            d.update(approach=None,alternate=None,target_reroutes=0,lip_jump=False,leg=None,trail=[])
        d.update(target=m.id,phase='寻路',last=[f.x,f.y],terrain=terrain(at,m))
        save_report(d)
        try:
            if safes and m.item=='chest_safe':
                collect_safe(c,at,m,d)
                d['stalls']=0
                if budget(d)>0:f=resume_position(c,at,d)
                continue
            if d.get('hook_road'):
                f=city_hook.follow(c,at,m,d)
            elif d.get('street_leg'):
                f=city_chest.follow(c,at,m,f,d)
            elif d.get('hook_leg'):
                f=chest_hook.resume(c,at,m,d)
            elif (lifts and not d.get('hook_watch') and (lift:=chest_lift.entry(m))
                  and lift[1]['lower']['npc'] and not (f.distance(m)<10 and prompt(c.grab(),m))):
                f=chest_lift.run(c,at,m,d,f,lift)
            elif hooks and ((choices:=hook_step.maps(m)) or d.get('hook_watch')):
                import hook_scout
                rows=hook_scout.charts(m,choices)
                def attempt(now):
                    return chest_hook.seek(c,at,m,d,choices,rows,now)
                if d.get('hook_watch'):f=attempt(f)
                else:f=travel(c,m,f,d,on_hook=attempt)
            else:f=travel(c,m,f,d)
            d.pop('remaining_side',None)
            ensure(progress().get(m.id) not in FINAL,'巡查期间目标已被标记，不操作')
            if isolation or d.get('street_leg'):collection.recheck(at,d,m)
            mark(m.id,'到附近')
            d.update(phase='核对交互',last=[f.x,f.y])
            save_report(d)
            try:verify_chest(c,m,f,d,**verification)
            except MissingPrompt:
                if d.get('street_leg'):raise Stop('街道箱前未核实免费开箱提示，保留站位，未按键')
                if d.get('hook_leg'):raise Stop('钩索后没有唯一开箱提示，保留断点，未跳跃或换侧')
                f=retry_entrance(c,at,m,f,d)
                verify_chest(c,m,f,d,**verification)
            d['stalls']=0
            if budget(d)>0:f=position(c,walk_only=True) if streets else position(c)
        except Blocked as e:
            if d.get('hook_road'):raise Stop('街道钩索入口受阻，保留断点')
            if d.get('street_leg'):raise Stop('街道箱前受阻，保留断点') from e
            if d.get('hook_leg') or d.get('hook_watch'):raise Stop('钩索短线遇阻，保留断点，不沿普通地面绕行') from e
            d.pop('remaining_side',None)
            if isolation:collection.recheck(at,d,m)
            if progress().get(m.id) not in FINAL:mark(m.id,'受阻')
            why=str(e)
            gate=pending_gate(d['terrain'],progress())
            if gate and gate not in why:why+='，请核对附近机关 '+gate
            elif d['terrain']['other_heights']:why+='，附近存在高度差'
            d['skipped'][m.id]=why
            d['stalls']=d.get('stalls',0)+1
            c.log(m.id+' '+why)
            save_report(d)
            f=position(c)
    d.update(phase='达到目标' if len(d['opened'])>=count else '本段结束')
    save_report(d)
    return f"已核实 {len(d['opened'])}/{count}，跳过 {len(d['skipped'])} 个，待核验 {len(d['uncertain'])} 个。"+' '.join(d['opened'])

def ledge_direction(f,m,blocks):
    if not 5.6<f.distance(m)<=10:return None
    options=[]
    for i,k in enumerate(('D','SD','S','SA','A','WA','W','WD')):
        a=math.radians(f.angle)+i*math.pi/4
        dst=point(f.x+11*math.cos(a),f.y+11*math.sin(a))
        if dst.distance(m)>8 or paths.obstructed(f,[dst],blocks):continue
        options.append((dst.distance(m),k))
    return min(options)[1] if options else None

def flank(f,m,key,blocks):
    angle=math.radians(f.angle)+('D','SD','S','SA','A','WA','W','WD').index(key)*math.pi/4
    dx,dy=math.cos(angle),math.sin(angle)
    choices=[]
    for sign in (-1,1):
        sx,sy=-dy*sign,dx*sign
        side=point(f.x+sx*12,f.y+sy*12)
        turn=point(side.x+dx*10,side.y+dy*10)
        end=point(m.x+sx*5,m.y+sy*5)
        line=[side,turn,end]
        if any(not (0<=p.x<6144 and 0<=p.y<4096) for p in line):continue
        if paths.obstructed(f,line,blocks):continue
        score=sum(paths.segment_cost(a,b,paths.cost_grid()) for a,b in zip([f]+line,line))
        if math.isfinite(score):choices.append((score,line))
    return min(choices,key=lambda p:p[0])[1] if choices else []

def retry_entrance(c,at,m,f,d):
    h=d['terrain']
    gate=pending_gate(h,progress())
    if gate:raise Blocked('没有开箱提示，附近机关 '+gate+' 尚未核实')
    if d.get('alternate') or d.get('target_reroutes',0)>=2:
        raise Blocked('缺少 F 提示，本轮不再改道')
    if f.distance(m)>10:
        raise Blocked('没有稳定的来向记录或已偏离目标')
    # Never move away from an actionable prompt, a conversation, or a selection menu.
    for _ in range(2):
        a=c.grab()
        ensure(exploring(a),'场景已改变，停止换侧')
        q=Page(words(a,(895,410,1470,742),1.6))
        q.guard()
        if any(w.score>=.65 and (len(w.s)>1 or w.s.upper()=='F') for w in q.items):
            raise Blocked('附近还有其他交互提示，未尝试绕行')
        c.hold(.18)
    f=position(c,f)
    blocks=paths.failed()
    key=ledge_direction(f,m,blocks)
    if key and not d.get('lip_jump') and not d.get('jump_unavailable'):
        from field_runner import ready
        if ready(c):raise Blocked('跑图角色刚切换，需重新核对附近交互')
        d.update(lip_jump=True,phase='寻路')
        checkpoint(d)
        c.log(m.id+' 未见交互，向可通行一侧短跳后重新核对')
        old=f
        step_over(c,key)
        f=position(c,f,walk_only=True)
        d.update(steps=d.get('steps',0)+1,last=[f.x,f.y],phase='核对交互')
        checkpoint(d)
        if f.distance(m)>=12:raise Blocked('短跳后已离开交互范围')
        if f.distance(old)>1.6 or prompt(c.grab(),m):return f
        line,origin=flank(f,m,key,blocks),'绕过近处台阶'
    else:
        if not (d.get('approach') or h['similar_heights']):
            raise Blocked('没有稳定的来向记录')
        line,origin=paths.alternate(f,m,d.get('approach'),bearings(at,m,h),blocks)
    if not line:raise Blocked('未找到其他可尝试的接近方向')
    d['remaining_side']=[[p.x,p.y] for p in line]
    d['alternate']=origin
    d['target_reroutes']=d.get('target_reroutes',0)+1
    d['reroutes']=d.get('reroutes',0)+1
    d.setdefault('alternates',{})[m.id]=origin
    d['phase']='寻路'
    save_report(d)
    c.log(m.id+' 未见开箱提示，换侧接近一次，参考 '+origin)
    try:f=follow(c,m,f,d,line)
    except Collision as e:
        paths.remember_wall(e.f,e.goal,m.id)
        raise Blocked('备用入口受阻') from e
    d.pop('remaining_side',None)
    d.update(phase='核对交互',last=[f.x,f.y])
    save_report(d)
    return f

def opening(c,m,f,*,detect=None,room=False,landing=None,street=None):
    read=detect or prompt
    if room:
        from indoor_lock import near
        ensure(f is None and m.item=='chest_safe' and detect is not None,'室内目标不正确')
        near(c,m)
    else:
        from gate_route import near_panel
        ensure(f.distance(m)<12,'目标不在附近')
        if near_panel(f,m):return False
    ensure(progress().get(m.id) not in FINAL,'宝箱状态有变化')
    a=c.grab()
    first=read(a,m)
    if not first:return False
    for _ in range(12):
        if not icon_rows(a):break
        c.hold(.5)
        a=c.grab()
    else:raise Stop('仍有上次奖励提示，未重复交互')
    p=Page(words(a,(0,0,1919,1039)))
    p.guard()
    ensure(not p.any('是否','消耗','钥匙','花费','领取','交谈','确认','兑换','已获得','解锁','需要支付','打开商店','钩索','升跃装置'),'存在其他交互提示')
    b=c.grab()
    second=read(b,m,2.3)
    if not second or first[0]!=second[0] or math.dist(first[1],second[1])>4:return False
    if room:near(c,m)
    elif landing is not None:
        import chest_hook
        before=f
        _,_,f1,f=chest_hook.pair(c)
        ensure(all(landing.distance(q)==0 and q.distance(before)<1 and q.distance(m)<5
                   for q in (f1,f)),'钩索后站位偏离，未开箱')
    elif street is not None:
        last=f
        f=position(c,last,walk_only=True)
        ensure(street.near(f) and f.distance(last)<.85,'箱前位置变化，未按键')
    else:f=position(c,f,walk_only=True) if detect else position(c,f)
    fresh=c.grab()
    if (not room and (f.distance(m)>=12 or near_panel(f,m))) or not exploring(fresh):return False
    x,y=second[1]
    if not same_spot(b,fresh,(x,y),47,13) or not same_spot(b,fresh,(945,y),15,15):return False
    return True
def verify_chest(c,m,f,d,*,at=None):
    if d.get('isolation'):ensure(at is not None and d.get('all_mode'),'缺少跨区地图或自动收集标记')
    if m.unlock_marker is True:
        ensure(not d.get('all_mode') and m.id in d.get('ids',[]),'存在解锁条件，未自动尝试开箱')
    if d.get('hook_leg'):
        import hook_step
        r=d['hook_leg']
        if r.get('kind')=='ascent':
            import chest_lift
            ensure(d.get('lifts') is True and r['stage']=='near','未核实升跃站位，未开箱')
            landing=chest_lift.upper_map(m,r)
        else:
            entry=hook_step.maps(m).get(r['setup'])
            ensure(d.get('hooks') is True and entry and r['stage']=='near' and r['target']==m.id and
                   r['digest']==hook_step._DIGEST,'钩索断点不匹配，未开箱')
            landing=hook_step.Surface(entry[1])
        opened=opening(c,m,f,landing=landing)
    elif d.get('street_leg'):
        import city_chest
        city_chest.validate_leg(d,True)
        chart=city_chest.bank()[m.id]
        ensure(chart.matches(m) and (chart.near(f) or chart.prompt_site(f)),'偏离箱前站位')
        opened=city_chest.view.verify(c,at,m,f,d,chart)
    else:opened=opening(c,m,f)
    if not opened:raise MissingPrompt('未核实 F 开箱提示')
    ensure(budget(d)>0 and not d.get('pending'),'本轮开箱次数已达上限或有未核对操作')
    if d.get('all_mode'):
        import collection
        collection.recheck(at,d,m)
        ensure(progress().get(m.id)!='受阻','此点已受阻，未交互')
        if d.get('street_leg'):
            ensure(city_chest.allowed(at,m,d.get('isolation'),progress(),collection.load('开箱记录')),
                   '街道箱状态或邻近目标变化，未按键')
    ensure(progress().get(m.id) not in FINAL,'刚刚已核验或已发送 F')
    d.update(phase='核对奖励',pending=m.id,pending_at=time.time())
    save_report(d)
    mark(m.id,'操作待定')
    c.tap('F')
    frames=capture_receipt(c,m,d['ticket'],exclusive=bool(d.get('isolation')))
    record(m,d,frames)
    c.log(m.id+' 已核实开箱回执')

def capture_receipt(c,m,ticket,*,exclusive):
    frames=[]
    start=time.monotonic()
    for t in RECEIPT_TIMES:
        # Do not read the same frame twice while catching up after a slow grab.
        c.hold(max(t-(time.monotonic()-start),.23))
        a=c.grab()
        frame=np.zeros((1080,1920,3),np.uint8)
        frame[263:808,1540:1917]=a[263:808,1540:1917]
        frame[410:742,895:1470]=a[410:742,895:1470]
        frames.append(frame)
    folder=DATA/'开箱凭据'
    folder.mkdir(exist_ok=True,parents=True)
    cache=tempfile.NamedTemporaryFile(dir=folder,delete=False)
    try:
        with cache:
            np.savez_compressed(cache,right=np.stack([a[263:808,1540:1917] for a in frames]),
                                prompt=np.stack([a[410:742,895:1470] for a in frames]),ticket=ticket)
        destination=folder/(m.id+'.npz')
        if exclusive:
            # Win32 rename is exclusive. Never overwrite an existing receipt on a racing write.
            os.rename(cache.name,destination)
        else:os.replace(cache.name,destination)
    finally:
        if os.path.exists(cache.name):os.unlink(cache.name)
    return frames

def icon_rows(a):
    from client import ROOT
    strip=a[265:802,1606:1684]
    found={}
    with np.load(ROOT/'chest_key.npz',allow_pickle=False) as refs:
        for name,key in [('晶体','gem'),('盎司','coin'),('声望','rep')]:
            t=refs[key]
            _,conf,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(strip,t,cv2.TM_CCOEFF_NORMED))
            if conf>.76:found[name]=y+265+t.shape[0]//2
    return found
def crystal_quantity(a,y):
    # Read the whole bright quantity, including any trailing digits. Only
    # used for a named crystal row aligned above a recognised coin icon.
    stripe=a[y-11:y+11,1779:1890,0]
    columns=np.flatnonzero(stripe.max(0)>205)
    if not len(columns) or columns[0]>12 or columns[-1]>95:return None
    box=(1779+int(columns[0])-5,y-11,1779+int(columns[-1])+7,y+11)
    votes=[]
    for scale in (2.6,3.,3.5,4.):
        parts=words(a,box,scale)
        if len(parts)!=1:continue
        match=re.fullmatch(r'[xX×]([1-9][0-9]{0,5})',parts[0].s)
        if match:votes.append(int(match[1]))
    if len(set(votes))>1:return -1
    return votes[0] if len(votes)>=2 else None

def toast(a):
    icons=icon_rows(a)
    q=Page(words(a,(1540,265,1916,802),1.75))
    rows={}
    for w in q.items:
        if w.x<1630:continue
        y=next((yy for yy in rows if abs(yy-w.y)<12),w.y)
        rows[y]=rows.get(y,'')+w.s
    result={}
    for y,line in sorted(rows.items()):
        if line in ('反应釜晶体','反应金晶体') and 35<icons.get('盎司',0)-y<51:
            amount=crystal_quantity(a,y)
            if amount is not None:result['晶体']=amount
        qty=re.search(r'[xX×](\d{1,6})$',line)
        if qty:
            n=int(qty[1])
            for k,v in icons.items():
                if abs(y-v)<12 and n>0:result[k]=n
            for k,names in {'晶体':['反应釜晶体','反应金晶体','反应釜','反应金'],'盎司':['盎司','益司'],'声望':['声望']}.items():
                if any(text in line for text in names) and n>0:result[k]=n
    if '晶体' in icons and '盎司' in icons and '声望' in icons and 35<icons['盎司']-icons['晶体']<51 and icons['声望']-icons['盎司']>35:
        result['图标组合']=1
    # A blank list is different from a row whose numbers were unreadable.
    if not icons and not result and not any(w.x>=1630 and w.y<760 for w in q.items):
        result['无奖励栏']=1
    elif icons and not result:result['图标仍在']=1
    return result
def proof(frames):
    from oksp_receipt import cross_check
    frames=list(frames)
    rows=[toast(a) for a in frames]
    evidence=consistent(rows)
    if evidence and not cross_check(frames,rows)['conflict']:
        return evidence

def consistent(rows):
    # A matching layout identifies the page, never a second quantity.
    # Examine the entire burst, even if the first two frames look conclusive.
    seen={}
    observations=[]
    best=None
    ended=False
    for data in rows:
        # Never stitch two bursts into a receipt when a list disappeared.
        if data.get('无奖励栏'):
            if seen:ended=True
            continue
        if not data:continue
        if ended:return None
        quantities={k:data[k] for k in ('晶体','盎司','声望') if k in data}
        if any(type(v)!=int or v<=0 or seen.get(k,v)!=v for k,v in quantities.items()):
            return None
        seen.update(quantities)
        if len(quantities)<2 or not ('晶体' in quantities or data.get('图标组合')):continue
        for prev in observations:
            shared={k:v for k,v in quantities.items() if k in prev}
            if len(shared)>=2 and (not best or len(shared)>len(best)):best=shared
        observations.append(quantities)
    return best
def record(m,d,frames):
    ensure(d.get('pending')==m.id and progress().get(m.id) in ('操作待定','待核验'),'未匹配待核验操作')
    evidence=journal_proof(frames,d)
    if not evidence or read_prompt(frames[-1][410:742,895:1470],m,1.6):
        mark(m.id,'待核验')
        raise Stop(m.id+' 缺少两帧一致的奖励证据，保留待核验，不重复开箱')
    save_evidence(m,d,evidence)

def save_evidence(m,d,evidence):
    ensure(d.get('pending')==m.id and progress().get(m.id) in ('操作待定','待核验'),'没有对应的待核验开箱')
    log=DATA/'开箱记录.json'
    old=json.loads(log.read_text('utf8')) if log.is_file() else {}
    if m.id in old:
        ensure(matches(old[m.id],d['ticket'],evidence),'已有不同的开箱记录，未覆盖')
    else:
        row={'证据':'双帧奖励回执','ticket':d['ticket'],'at':int(time.time()),**evidence}
        write_json(log,{**old,m.id:row})
    d.setdefault('receipts',{})[m.id]=evidence
    if d.get('all_mode'):d.setdefault('receipt_tickets',{})[m.id]=d['ticket']
    d['pending']=None
    d['opened'].append(m.id)
    d.pop('street_leg',None)
    if d.get('hook_leg'):d.setdefault('hook_history',[]).append(d.pop('hook_leg'))
    d.update(phase='达到目标' if len(d['opened'])>=d['goal'] else '已确认')
    mark(m.id,'已确认')
    save_report(d)


def intercept(c,d,m):
    """One already-triggered encounter. Reserve the attempt before sending combat input."""
    ensure('defense' not in d,'本段已经接战过一次，不再输出')
    for _ in range(2):
        a=c.grab()
        ensure(not exploring(a) and hud(a),'未连续确认战斗界面')
        c.hold(.09)
    ensure(progress().get(m.id) not in FINAL,'目标状态变化')
    d['defense']={'from':list(d['last']),'state':'接战中','ticket':d['ticket']}
    checkpoint(d)
    combat(c,strict=True)
    return after_defense(c,d,m,position(c,walk_only=True))

def after_defense(c,d,m,f):
    from field_runner import ready
    info=d['defense']
    origin=point(*info['from'])
    ensure(f.distance(origin)<65 and f.distance(m)<=720,'战后定位跳变，未继续寻路')
    ensure(progress().get(m.id) not in FINAL,'目标状态变化')
    if ready(c):f=position(c,f,walk_only=True)
    ensure(f.distance(origin)<65 and f.distance(m)<=720,'切回跑图角色后定位变化')
    info.update(state='已回到探索',at=[f.x,f.y])
    d.update(last=[f.x,f.y],trail=[],leg=None)
    d.pop('remaining_side',None)
    checkpoint(d)
    return f

def grid_distance(page,*,minimum=.61):
    """Read the grid objective, never an unrelated world marker or quest."""
    page.guard()
    # A tracked marker can overlay the right edge of this exact title.
    if not page.find('关闭故障电网','关闭故障电网<',region=(112,390,221,448),minimum=.7):return None
    if not page.find('按下重置',region=(116,541,221,569),minimum=.60):return None
    # With the comma cropped out, the first complete phrase centres at 163.
    desc=[w for w in page.items if 451<=w.y<=477 and w.score>=.70
          and (165<=w.x<=395 or (158<=w.x<165 and w.s=='使用液银操控'))]
    if len(desc)==2:
        desc.sort(key=lambda w:w.x)
        if not (desc[0].x<=205 and desc[1].x>=320 and abs(desc[0].y-desc[1].y)<=4):return None
    elif len(desc)!=1:return None
    text=''.join(w.s for w in desc)
    if not text.startswith('使用液银操控') or '电激核心' not in text:return None
    distance=[w for w in page.items if 82<=w.x<=175 and 506<=w.y<=537]
    if len(distance)!=1 or distance[0].score<minimum:return None
    hit=re.fullmatch(r'(0|[1-9][0-9]?)m',distance[0].s)
    return int(hit[1]) if hit else None

def grid_departure(frame):
    # The objective can remain visible while the event exit message is on screen.
    scene=Page(words(frame,(726,873,1203,943),2.1))
    scene.guard()
    return bool(scene.find('离开突发事件区域',region=(931,895,991,929),minimum=.74))

def grid_arrival(c,f,m):
    reads=[]
    for scale,zoom in ((1.55,1.5),(2.5,3.)):
        a=c.grab()
        ensure(exploring(a),'到达后已离开探索界面')
        ensure(not grid_departure(a),'已离开突发事件区域，未记录电网距离')
        page=Page(words(a,(8,372,553,589),scale))
        full=grid_distance(page)
        # The small gold distance may be missing when the description splits on foliage.
        row=words(a,(65,495,169,542),zoom)
        outside=[w for w in page.items if not (82<=w.x<=175 and 506<=w.y<=537)]
        tile=Page(outside+row)
        tight=grid_distance(tile)
        present=[w.s for w in page.items if 82<=w.x<=175 and 506<=w.y<=537]
        cropped=[w.s for w in row if 82<=w.x<=175 and 506<=w.y<=537]
        observed=tight if tight is not None else full
        if present and cropped and present!=cropped:observed=None
        elif observed is None and present and present==cropped:
            # Two low-scoring copies can veto arrival, never authorize it.
            far=grid_distance(page,minimum=.54)
            if far is not None and far>4 and grid_distance(tile,minimum=.54)==far:
                observed=far
        reads.append(observed)
        c.hold(.13)
    g=position(c,f,walk_only=True)
    ensure(g.distance(f)<2 and g.distance(m)<=7,'电网位置变化，未记录抵达')
    meters=reads[0] if reads[0]==reads[1] else None
    # A planar fix cannot establish elevation or prove that a prop can be grabbed.
    status='距离未核实' if meters is None else '复核楼层' if meters>4 else '到附近'
    return g,dict(map_pixels=round(g.distance(m),2),meters=meters,status=status,solved=False)

def approach_puzzle(c,at,m,ticket,*,defend=False,check_lock=True):
    """No puzzle input or F. Combat requires explicit opt-in and a verified encounter."""
    ensure(type(defend) is bool,'接战选项无效')
    from atlas_guide import is_puzzle
    ensure(is_puzzle(m) and m.walkable,'只有已核实的地面机关或游戏锁箱可寻路')
    ensure(progress().get(m.id) not in FINAL,'已处理或有未核实的交互')
    c.begin()
    file=DATA/'机关寻路.json'
    d=json.loads(file.read_text('utf8')) if file.is_file() else {}
    if d.get('mode')!='puzzle' or d.get('target')!=m.id or d.get('phase')!='寻路':
        d=dict(mode='puzzle',target=m.id,phase='寻路',steps=0,reroutes=0,target_reroutes=0)
    d.update(ticket=ticket,terrain=terrain(at,m))
    f=position(c,walk_only=True)
    ensure(f.distance(m)<=720,'目标距离超过 720 地图像素，请先接近对应区域')
    if d.get('defense',{}).get('state')=='接战中':
        f=after_defense(c,d,m,f)
    d['last']=[f.x,f.y]
    checkpoint(d)
    try:
        try:
            f=travel(c,m,f,d)
        except Encounter:
            if not defend or 'defense' in d:raise
            f=intercept(c,d,m)
            f=travel(c,m,f,d)
        ensure(f.distance(m)<=7,'未稳定接近机关，已停止')
        ensure(progress().get(m.id) not in FINAL,'目标状态已改变')
        if m.item=='chest_safe' and check_lock:
            from safe_task import survey_arrival
            f,check=survey_arrival(c,m,f)
            ensure(progress().get(m.id) not in FINAL,'目标状态已改变')
            d.update(lockbox=check,phase=check['status'],last=[f.x,f.y])
            checkpoint(d)
            if not check['prompt_verified']:
                mark(m.id,'受阻')
                return m.id+' 已到平面坐标，'+check['status']+'。未交互'
            mark(m.id,'到附近')
            return f"{m.id} 已核实保险箱提示和任务距离 {check['meters']} 米，未按 F、未开箱"
        if m.item=='explore_grid':
            f,check=grid_arrival(c,f,m)
            ensure(progress().get(m.id) not in FINAL,'目标状态已改变')
            if m.id=='SP2283' and m.dist(4968,612.8)<=2:
                check['side']='south' if f.x<4973 and f.y>=615 else 'unverified'
            d['grid']=check
            if check['status']!='到附近':
                d.update(phase=check['status'],last=[f.x,f.y])
                checkpoint(d)
                mark(m.id,'受阻')
                reason='未连续读到相同的任务距离' if check['meters'] is None else f"任务仍有 {check['meters']} 米，请核查楼层和入口"
                return m.id+' 已到平面坐标，'+reason+'。未抓取或开箱'
        mark(m.id,'到附近')
        d.update(phase='到附近',last=[f.x,f.y])
        checkpoint(d)
        return m.id+' 已到平面附近。没有自动触发机关或核实解谜结果'
    except Blocked as e:
        if progress().get(m.id) not in FINAL:mark(m.id,'受阻')
        d.update(phase='受阻',reason=str(e))
        checkpoint(d)
        raise PuzzleBlocked(str(e)) from e
