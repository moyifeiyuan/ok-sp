"""One revision-scoped view of exploration progress. Only existing verified flows may act."""
from collections import Counter
import json
import math

import atlas_store as store
import chest_run as ch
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


def guard(count, safes):
    done, state = store.progress(), load('宝箱巡查')
    pending = unresolved(done, load('开箱记录'), state, load('锁箱任务'))
    if pending:
        raise Stop('先核对上次交互 '+ '、'.join(pending[:6])+'，未继续收集')
    if state and not isinstance(state.get('phase'),str):
        raise Stop('原巡查记录不完整，未继续收集')
    if state.get('phase') in IN_FLIGHT and (state.get('ids') or state.get('goal') != count
            or state.get('safes',False) != safes or not state.get('all_mode')):
        raise Stop('已有不同的未完成巡查，保留原路线和上限')


def gate(at, m, done):
    return pending_gate(terrain(at,m),done) if m.item in store.SIMPLE else ''


def options(at, points, done):
    # Re-evaluate after each fresh position. A nearby mechanism is a reason
    # to postpone, not proof that solving it will open this specific box.
    return [m for m in points if done.get(m.id) not in (*ch.FINAL,'受阻') and not gate(at,m,done)]


def snapshot(at, count=3, safes=False):
    import felix_route
    done, log, state = store.progress(), load('开箱记录'), load('宝箱巡查')
    pending = unresolved(done, log, state, load('锁箱任务'))
    last = load('上次定位')
    coords = last.get('x'), last.get('y')
    located = all(type(v) in (int,float) and math.isfinite(v) for v in coords)
    targets = [m for m in at.db.values() if included(m)]
    excluded_by_name = Counter('地标和兴趣点' if m.item in ('landmark','poi') else m.name
                               for m in at.db.values() if not included(m))
    available = {m.id for m in ch.pool(at,[],safes)}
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
    why = ''
    if not targets:
        why = '没有可核实的地图收集点'
    else:
        try:
            guard(count,safes)
        except Stop as exc:
            why = str(exc)
        if not why and not automatic:
            why = '当前没有可自动收集的新目标'
    import material_map
    return dict(revision=store.REV, available=at.available, tracked=len(targets), materials=material_map.catalog(at),
                excluded=len(at.db)-len(targets), excluded_by_name=dict(excluded_by_name),
                statuses=dict(totals), categories=types, zones=zones,
                pending=pending, can_start=not why, blocked_reason=why,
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
    log, done = load('开箱记录'), store.progress()
    receipts = report.get('receipts')
    tickets = report.get('receipt_tickets')
    if not isinstance(receipts,dict) or not isinstance(tickets,dict):
        return False
    for key in ids:
        receipt = receipts.get(key)
        if (done.get(key) != '已确认' or not linked(log,key,dict(ticket=tickets.get(key)))
                or not isinstance(receipt,dict) or reward(log[key])!=receipt
                or any(type(v) is not int for v in receipt.values())):
            return False
    return True


def run(c, at, count, safes, ticket):
    ch.validate(at,count,[],safes)
    info = snapshot(at,count,safes)
    if not info['can_start']:
        raise Stop(info['blocked_reason'])
    return ch.collect(c,at,count,[],ticket,safes=safes,all_mode=True)
