"""Separate ordinary-chest batches when a previous area's receipts remain inconclusive."""
import hashlib
import json
import math
import re
import time
from functools import lru_cache

import numpy as np

import atlas_store as store
import chest_run as ch
from client import Stop

NAME='跨区收集'
IN_PROGRESS={'找箱','寻路','核对交互','已确认','暂停'}
CLOSED={'达到目标','本段结束'}


def token(value):
    return type(value) is str and bool(re.fullmatch('[a-zA-Z0-9._-]{8,96}',value))


def stamp(path):
    if not path.is_file() or path.resolve()!=path:raise ValueError
    st=path.stat()
    return st.st_size,st.st_mtime_ns,st.st_ctime_ns


@lru_cache(maxsize=8)
def _proof(path,meta,m,ticket):
    if not 0<meta[0]<=32_000_000:return None
    if path!=ch.DATA/'开箱凭据'/(m.id+'.npz'):return None
    frames=ch.receipt_frames(m,ticket)
    if not frames:return None
    # Only data belonging to the original ticket. No attempt to reconstruct or grant a reward.
    one=frames[0][263:808,1540:1917]
    varied=any(not np.array_equal(one,a[263:808,1540:1917]) for a in frames[1:])
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if stamp(path)!=meta:return None
    return digest,meta[1]/1e9,varied


def proof(m,ticket):
    if not token(ticket) or not re.fullmatch('[a-zA-Z0-9_-]{1,48}',m.id):return None
    path=store.WORLD/'开箱凭据'/(m.id+'.npz')
    try:return _proof(path,stamp(path),m,ticket)
    except (OSError,ValueError,RuntimeError,TypeError):return None


def footprint(at,done,log,old,safe,pending):
    """Require a completed, independent later receipt. Age or a manual progress mark cannot suffice."""
    from collection import reward
    if not pending or any(done.get(k)!='待核验' or k in log for k in pending):return
    if not at or not at.available or store.REV in ('','unconfigured'):return
    if any(k not in at.db or at.db[k].kind!='宝箱' or not at.db[k].zone for k in pending):return
    if old.get('all_mode') or old.get('hook_watch') or old.get('hook_leg') or old.get('uncertain') or old.get('isolation'):return
    if any(old.get(k) for k in ('return_room','corridor_job','corridor_unknown','loft_job')):return
    pins={}
    tickets=set()
    last=0.
    if old:
        k=old.get('pending')
        if (old.get('phase')!='核对奖励' or k not in pending or k!=old.get('target') or
                not ch.eligible(at.db[k]) or not token(old.get('ticket')) or old.get('opened')!=[]
                or type(old.get('goal')) is not int or not 1<=old['goal']<=293
                or type(old.get('ids')) is not list or (old['ids'] and k not in old['ids'])):return
        when=old.get('pending_at')
        if type(when) not in (int,float) or not math.isfinite(when) or when<=0:return
        result=proof(at.db[k],old['ticket'])
        if not result or result[1]<when:return
        pins[k]=result[0]
        tickets.add(old['ticket'])
        last=max(result[1],stamp(ch.STATE)[1]/1e9)
    if safe:
        k=safe.get('target')
        if (safe.get('phase')!='待核验' or k not in pending or k in pins or
                at.db[k].item!='chest_safe' or not token(safe.get('ticket')) or
                type(safe.get('step')) is not int or safe['step']<1 or not safe.get('reason')):return
        pins[k]='lock'
        tickets.add(safe['ticket'])
        last=max(last,stamp(store.WORLD/'锁箱任务.json')[1]/1e9)
    if set(pins)!=set(pending):return
    zones=sorted({at.db[k].zone for k in pending})
    # Deterministic earliest anchor keeps the binding stable across new successful batches.
    candidates=[]
    for k,r in log.items():
        if not reward(r) or r.get('证据')!='双帧奖励回执' or k not in at.db or done.get(k)!='已确认':continue
        m=at.db[k]
        if not m.walkable or m.item not in store.SIMPLE or m.zone in zones or not m.zone:continue
        t,when=r.get('ticket'),r.get('at')
        if not token(t) or t in tickets or type(when) is not int or not last<when<=time.time():continue
        candidates.append((when,k))
    for when,k in sorted(candidates):
        r=log[k]
        ref=proof(at.db[k],r['ticket'])
        if not ref or not ref[2] or ref[1]<=last:continue
        raw=json.dumps([store.REV,pins,old,safe,k,r,ref[0],zones],sort_keys=True,
                       allow_nan=False,separators=(',',':')).encode()
        return dict(revision=store.REV,held=sorted(pins),zones=zones,anchor=k,
                    digest=hashlib.sha256(raw).hexdigest())


def scope(at,done,log,old,safe,pending):
    try:return footprint(at,done,log,old,safe,pending)
    except (TypeError,KeyError,ValueError,OverflowError,OSError,RuntimeError):
        return None


def verify_anchor(at,info,cancel):
    # A preview uses only local metadata. The control path additionally re-reads
    # the actual amounts and checks for conflicts before opening any input session.
    from collection import load,reward
    key=info['anchor']
    result=ch.audit(at.db[key],cancel)
    if (result.get('id')!=key or result.get('stage')!='结束' or not result.get('linked') or
            not result.get('recorded') or not result.get('reward') or
            result['reward']!=reward(load('开箱记录').get(key)) or cancel.is_set()):
        raise Stop('后续独立到账回放未通过，保留原记录，未跨区移动')


def permitted(at,m,info):
    if not info:return True
    if (m.id in info['held'] or m.zone in info['zones'] or not m.zone or not m.walkable or
            m.item!='chest_white' or m.access or m.unlock_marker is not False or m.z is None):return False
    if (store.WORLD/'开箱凭据'/(m.id+'.npz')).exists():return False
    # Different labels can overlap at a boundary or across stacked floors.
    if any(m.dist(at.db[k].x,at.db[k].y)<=36 for k in info['held']):return False
    return not any(p.id!=m.id and p.kind=='宝箱' and p.dist(m.x,m.y)<24 and p.floor==m.floor
                   for p in at.db.values())


def check_transfer(state,issuing):
    leg=state.get('hook_leg') or {}
    if leg.get('stage')!='issued':return
    # Only the single inline guard after writing intent and before calling tap may pass.
    if (not issuing or issuing.get('ticket')!=state.get('ticket') or
            issuing.get('hook_leg')!=leg or leg.get('source')!=state.get('ticket')):
        raise Stop('上次钩索转场尚未核实，不重复挂钩')


def validate(state,scope,count,hooks=None,*,issuing=None):
    if not state:
        if (store.WORLD/(NAME+'.json')).exists():raise Stop('跨区记录为空，未覆盖')
        return
    if not isinstance(state.get('phase'),str):raise Stop('跨区收集记录缺少有效阶段')
    opened=state.get('opened')
    limit=state.get('goal')
    if (not isinstance(opened,list) or not all(type(k) is str for k in opened) or
            len(set(opened))!=len(opened) or type(limit) is not int or not 1<=limit<=293 or len(opened)>limit
            or not isinstance(state.get('skipped'),dict) or not isinstance(state.get('receipts',{}),dict)
            or not isinstance(state.get('receipt_tickets',{}),dict) or not isinstance(state.get('hook_leg',{}),dict)
            or state['phase'] not in IN_PROGRESS|CLOSED or type(state.get('hooks',False)) is not bool
            or any(state.get(k) for k in ('return_room','corridor_job','corridor_unknown','loft_job','mode'))
            or state.get('all_mode') is not True
            or state.get('ids')!=[] or state.get('safes') is not False or not token(state.get('ticket'))
            or not isinstance(state.get('isolation'),dict) or not state.get('isolation')
            or state.get('pending') or state.get('uncertain')!=[]):
        raise Stop('跨区收集仍有未核实的步骤，保留原记录')
    watch=state.get('hook_watch')
    if watch and (not isinstance(watch,dict) or state.get('hooks') is not True or
                  watch.get('target')!=state.get('target') or state.get('hook_leg') or state['phase']!='寻路'):
        raise Stop('跨区钩索观察断点异常，保留原记录')
    leg=state.get('hook_leg')
    if leg:
        if (state.get('lifts' if leg.get('kind')=='ascent' else 'hooks') is not True or leg.get('target')!=state.get('target')
                or leg.get('stage') not in ('issued','walk','near') or state['phase'] not in ('寻路','核对交互')):
            raise Stop('跨区钩索断点异常，保留原记录')
        check_transfer(state,issuing)
    if state['phase'] in CLOSED:
        if state.get('hook_leg') or (state['phase']=='达到目标')!=(len(opened)==limit):
            raise Stop('跨区收集结束标记异常，未重开')
        return
    if (not scope or scope!=state['isolation'] or state.get('goal')!=count
            or hooks is not None and state.get('hooks',False)!=hooks):
        raise Stop('跨区收集断点与原始记录或参数不一致，未继续')
