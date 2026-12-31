"""One revision-scoped view of exploration progress. Only existing verified flows may act."""
from collections import Counter
import json
import math

import atlas_store as store
import chest_run as ch
import collection_hold as hold
from atlas_guide import terrain, pending_gate
from client import Stop

from atlas_store import EXTRAS, included

PENDING = ('待核验', '操作待定')
IN_FLIGHT = ('寻路', '核对交互', '核对奖励', '已确认', '暂停')


def load(name):
    path = store.WORLD/(name+'.json')
    if not path.exists():
        return {}
    if path.stat().st_size > 8_000_000:
        raise Stop(name+'过大，已停止收集')
    obj = json.loads(path.read_text('utf-8-sig'))
    if not isinstance(obj,dict):
        raise Stop(name+'格式异常，未执行收集')
    return obj


def reward(row):
    if not isinstance(row,dict) or not isinstance(row.get('证据'),str) or not row['证据'].strip():
        return {}
    amounts = {k:row[k] for k in ('晶体','盎司','声望') if k in row}
    return amounts if len(amounts)>=2 and all(type(n) is int and n>0 for n in amounts.values()) else {}


def linked(log, key, state):
    ticket = state.get('ticket')
    row = log.get(key)
    return bool(isinstance(ticket,str) and ticket and reward(row) and row.get('ticket')==ticket)


def unresolved(done, log, state, safe):
    pending = {key for key, value in done.items() if value in PENDING}
    uncertain = state.get('uncertain', [])
    if not isinstance(uncertain, list) or any(not isinstance(k,str) for k in uncertain):
        raise Stop('宝箱待核验清单损坏')
    for key in [*uncertain, state.get('pending')]:
        if key:
            if not isinstance(key,str):
                raise Stop('待核验目标编号异常')
            if done.get(key) != '已确认' or not linked(log,key,state):
                pending.add(key)
    if safe:
        key = safe.get('target')
        if not isinstance(key,str) or not key or not safe.get('phase'):
            raise Stop('锁箱进度异常')
        if safe['phase'] in ('准备交互','转盘','待核验') and (done.get(key) != '已确认' or not linked(log,key,safe)):
            pending.add(key)
    # A restored progress file cannot orphan wallet evidence and re-open the same box.
    pending.update(key for key in log if done.get(key) != '已确认')
    return sorted(pending)


_AUTO=object()


def guard(count, safes, *, at=None, expected=_AUTO, hooks=None, lifts=False, issuing=None, streets=None, grids=None):
    done,state,log,safe=store.progress(),load('宝箱巡查'),load('开箱记录'),load('锁箱任务')
    pending=unresolved(done,log,state,safe)
    isolated=load(hold.NAME)
    if 'grid_leg' in isolated or 'grid_leg' in state:
        import grid_batch
        if (not at or streets is False or safes or ('grid_leg' in isolated and 'grid_leg' in state)):
            raise Stop('电网跨区收集尚未结束，保留断点')
        owner=isolated if 'grid_leg' in isolated else state
        pending=grid_batch.guard_pending(at,owner,grids,pending,count)
    info=hold.scope(at,done,log,state,safe,pending) if at and not safes else None
    if ('grid_leg' in isolated and not info) or ('grid_leg' in state and info):
        raise Stop('电网批次的待核验区域已变化')
    hold.validate(isolated,info,count,hooks,issuing=issuing)
    current=isolated if info else state
    if ('grid_result' in current and current.get('phase') not in hold.CLOSED
            and not valid_receipts(current,log,done)):
        raise Stop('电网批次缺少对应奖励，暂停后续收集')
    if streets is not None and (type(streets) is not bool or (streets and safes)):raise Stop('街道收集参数异常')
    if 'hook_road' in current:
        import city_hook
        if grids:raise Stop('街道钩索断点与电网选项冲突')
        city_hook.validate(current,streets,hooks)
    if 'street_leg' in current:
        import city_chest
        city_chest.validate_leg(current,streets)
    leg=current.get('hook_leg') or {}
    if not isinstance(leg,dict):raise Stop('转场断点数据异常')
    if leg.get('kind')=='ascent' and not (lifts is True and current.get('lifts') is True):
        raise Stop('升跃尚未结束，需保留原先的升跃设置')
    if expected is not _AUTO and info!=expected:
        raise Stop('待核验范围变化，保留原巡查记录')
    if info:
        if isolated and isolated.get('opened') and not valid_receipts(isolated,log,done):
            raise Stop('跨区断点与本批已开宝箱凭据不一致')
        return info
    if pending:
        raise Stop('先核对上次交互 '+ '、'.join(pending[:6])+'，未继续收集')
    hold.check_transfer(state,issuing)
    if state.get('hook_watch') and hooks is False:
        raise Stop('有未结束的钩索观察，请使用原先的钩索设置')
    if state and not isinstance(state.get('phase'),str):
        raise Stop('原巡查记录不完整，未继续收集')
    if state.get('phase') in IN_FLIGHT and (state.get('ids') or state.get('goal') != count
            or state.get('safes',False) != safes or not state.get('all_mode')):
        raise Stop('已有不同的未完成巡查，保留原路线和上限')


def recheck(at,d,m=None,*,issuing=False):
    info=guard(d['goal'],d['safes'],at=at,expected=d.get('isolation'),hooks=d.get('hooks',False),
               lifts=d.get('lifts',False), issuing=d if issuing else None)
    if not info:return
    current=load(hold.NAME)
    if (current.get('ticket')!=d.get('ticket') or current.get('isolation')!=info or
            current.get('opened')!=d['opened'] or current.get('phase') in hold.CLOSED):
        raise Stop('跨区收集任务变化，未继续')
    if m is not None:
        if (current.get('target')!=m.id or at.db.get(m.id)!=m or not hold.permitted(at,m,info)
                or not options(at,[m],store.progress())):
            raise Stop('跨区收集目标不再满足条件，未交互')


def report(ticket):
    for name in (hold.NAME,'宝箱巡查'):
        state=load(name)
        if state.get('ticket')==ticket:return state
    return {}


def gate(at, m, done):
    if m.item not in store.SIMPLE:return ''
    return pending_gate(terrain(at,m),done) or ('核实解锁条件' if m.unlock_marker is True else '')


def options(at, points, done):
    # Re-evaluate after each fresh position. A nearby mechanism is a reason
    # to postpone, not proof that solving it will open this specific box.
    return [m for m in points if done.get(m.id) not in (*ch.FINAL,'受阻') and not gate(at,m,done)]


def snapshot(at, count=3, safes=False, *, hooks=False, lifts=False, streets=False, grids=False):
    import felix_route
    done, log, state = store.progress(), load('开箱记录'), load('宝箱巡查')
    pending = unresolved(done, log, state, load('锁箱任务'))
    batch=load(hold.NAME)
    for k in [batch.get('pending'),*batch.get('uncertain',[])]:
        if k and k not in pending:pending.append(k)
    pending.sort()
    why=''
    info=None
    try:
        if type(grids)!=bool or (grids and not streets):raise Stop('电网收集需要开启跨区行走')
        info=guard(count,safes,at=at,hooks=hooks,lifts=lifts,streets=streets,grids=grids)
    except Stop as exc:why=str(exc)
    last = load('上次定位')
    coords = last.get('x'), last.get('y')
    located = all(type(v) in (int,float) and math.isfinite(v) for v in coords)
    targets = [m for m in at.db.values() if included(m)]
    excluded_by_name = Counter('地标和兴趣点' if m.item in ('landmark','poi') else m.name
                               for m in at.db.values() if not included(m))
    available = {m.id for m in ch.pool(at,[],safes,include_gated=True)}
    if not felix_route.calibrated():
        available.discard(felix_route.ID)
    types, zones, totals = {}, {}, Counter()
    examples, postponed = [], []
    automatic = []
    for m in targets:
        reason = ''
        if m.id in pending:
            status = 'pending'
        elif done.get(m.id) == '已确认':
            value = log.get(m.id)
            status = 'reward' if m.kind=='宝箱' and reward(value) else 'marked'
        elif done.get(m.id) == '受阻':
            status = 'blocked'
        elif m.id in available and not hold.permitted(at,m,info):
            status='deferred'
        elif m.id in available:
            reason = gate(at,m,done)
            status = 'gate' if reason else 'automatic'
        elif m.kind=='解谜' and m.walkable:
            status = 'approach_only'
        elif m.item=='chest_safe' and not safes and ch.supported(m,True):
            status = 'lock_disabled'
        else:
            status = 'reference'
        group = EXTRAS.get(m.item, '思维图钉' if m.item=='explore_pin' else m.name)
        for counts in (totals, types.setdefault(group,Counter()), zones.setdefault(m.zone,Counter())):
            counts['total'] += 1
            counts[status] += 1
        if status in ('reward','marked','pending'):
            continue
        distance = round(m.dist(*coords),1) if located and m.floor == 'surface' else None
        row = dict(id=m.id,name=group,zone=m.zone,state=status,distance=distance)
        if reason:
            row['check_first'] = reason
            postponed.append(row)
        if status=='automatic':
            automatic.append(row)
        examples.append(row)
    def rank(row):
        return (row['distance'] if row['distance'] is not None else math.inf,row['id'])
    extra={}
    if grids and not why:
        import grid_batch
        extra['grid_candidates']=grid_batch.preview(at,count,info)
    if not targets:why='没有可核实的地图收集点'
    elif not why and not automatic and not extra.get('grid_candidates'):why='当前没有可自动收集的新目标'
    import material_map,grid_chain
    return dict(**extra,grid_chains=grid_chain.catalog(at,done),revision=store.REV, available=at.available, tracked=len(targets), materials=material_map.catalog(at),
                excluded=len(at.db)-len(targets), excluded_by_name=dict(excluded_by_name),
                statuses=dict(totals), categories=types, zones=zones,
                pending=pending, can_start=not why, blocked_reason=why,
                isolation=info, deferred_zones=info['zones'] if info else [],
                completed=totals['reward']+totals['marked'], reward_confirmed=totals['reward'],
                remaining=len(targets)-totals['reward']-totals['marked'],
                nearest=sorted(examples,key=rank)[:12], automatic=sorted(automatic,key=rank)[:8],
                check_first=sorted(postponed,key=rank)[:8], last_fix_at=last.get('at'),
                last_observation=last.get('observation'),
                all_marked=bool(targets) and not pending and totals['reward']+totals['marked']==len(targets),
                count=count, safes=safes)


def verified_batch(report, count):
    ids = report.get('opened')
    if (report.get('all_mode') is not True or report.get('goal') != count or
            not isinstance(ids,list) or len(ids) != count or not all(isinstance(i,str) for i in ids)
            or len(set(ids)) != count):
        return False
    return valid_receipts(report,load('开箱记录'),store.progress())


def valid_receipts(report,log,done):
    ids=report['opened']
    receipts = report.get('receipts')
    tickets = report.get('receipt_tickets')
    if not isinstance(receipts,dict) or not isinstance(tickets,dict):
        return False
    if 'grid_result' in report:
        import grid_prize
        result=report['grid_result']
        if not isinstance(result,dict) or not ids or ids[0]!=result.get('chest'):return False
        key=result.get('grid')
        if not isinstance(key,str) or done.get(key)!='已确认':return False
        grid=grid_prize.read(key)
        if (grid.get('phase')!='done' or grid.get('chest')!=ids[0] or grid.get('issued')!=result.get('issued')
                or tickets.get(ids[0])!=grid.get('issued') or grid.get('source')!=result.get('pickup')
                or grid.get('reward')!=receipts.get(ids[0])):return False
    for key in ids:
        receipt = receipts.get(key)
        if (done.get(key) != '已确认' or not linked(log,key,dict(ticket=tickets.get(key)))
                or not isinstance(receipt,dict) or reward(log[key])!=receipt
                or any(type(v) is not int for v in receipt.values())):
            return False
    return True


def launch_args(plan, hooks=False):
    args=[plan['count'],plan['safes']]
    if plan.get('isolation'):args.extend([hooks,plan['isolation']['digest']])
    elif hooks:args.append(True)
    return args


def binding(points,at,*,lifts=False,streets=False,grids=False):
    if (type(points)!=list or len(points) not in (2,3,4) or
            len(points)==3 and points[2] is not True or
            len(points)==4 and (type(points[2]) is not bool or type(points[3]) is not str)):
        raise Stop('无效的自动收集参数')
    ch.validate(at,points[0],[],points[1])
    hooks=points[2] if len(points)>2 else False
    info=guard(*points[:2],at=at,hooks=hooks,lifts=lifts,streets=streets,grids=grids)
    if (points[3] if len(points)==4 else None)!=(info['digest'] if info else None):
        raise Stop('收集范围与预览不一致，未执行')
    return hooks,info


def run(c, at, count, safes, ticket, *, hooks=False, lifts=False, expected=_AUTO, streets=False, grids=False):
    ch.validate(at,count,[],safes)
    info = snapshot(at,count,safes,hooks=hooks,lifts=lifts,streets=streets,grids=grids)
    if not info['can_start']:
        raise Stop(info['blocked_reason'])
    if expected is not _AUTO and expected!=info['isolation']:
        raise Stop('收集范围变化，未继续')
    flags={'hooks':True} if hooks else {}
    if lifts:flags['lifts']=True
    if streets:flags['streets']=True
    if grids:flags['grids']=True
    if info['isolation']:flags['isolation']=info['isolation']
    return ch.collect(c,at,count,[],ticket,safes=safes,all_mode=True,**flags)
