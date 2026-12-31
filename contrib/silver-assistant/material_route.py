"""Plan short local walks for one material, re-ranking after each visited point."""
import math
import re

import numpy as np
import time

import atlas_store as store
import chest_run as ch
from client import Stop
import collection
import material_map as mm
import material_trip as trip

FILE='材料批次'


def validate(name,count):
    if name not in mm.KINDS[2:] or type(count)!=int or not 1<=count<=6:
        raise ValueError('请选择一种突破材料，单批走访 1 到 6 个点')


def candidates(at,f,name,skip,reach):
    eligible=(m for m in mm.overlay(at).values() if not m.uncertain and m.name==name
              and m.id not in skip and f.distance(m)<=reach and m.item=='material')
    return sorted(eligible,key=lambda m:(f.distance(m),m.id))


def cooling(data):
    now=time.time()
    past={key:t for key,t in data.get('visited',{}).items()
          if type(t) in (float,int) and 0<=now-t<6*3600}
    for key,row in trip.receipts().items():
        at=row.get('at') if isinstance(row,dict) else None
        if type(at) in (int,float) and 0<=now-at<6*3600:past[key]=max(past.get(key,0),at)
    last=trip.saved()
    if (last.get('phase') in ('已靠近','入账已核实') and type(last.get('at')) in (float,int)
            and 0<=now-last['at']<6*3600):
        past[last['target']]=last['at']
    return past


def recent_blocks(data):
    now=time.time()
    return {key:t for key,t in data.get('blocked',{}).items()
            if type(t) in (int,float) and 0<=now-t<300}


def record_stop(data,result):
    key=result['target']
    data['visited']=cooling(data)
    data['blocked']=recent_blocks(data)
    if result['phase'] in ('受阻','位置变化'):
        data['blocked'][key]=time.time()
    else:
        data['visited'][key]=time.time()
        data['blocked'].pop(key,None)
    data['rows'].append(result)
    data.pop('active',None)
    data.pop('prior_ticket',None)


def current(name,count,*,travel=False):
    data=collection.load(FILE)
    if data and data.get('phase')=='走访中':
        if (data.get('name'),data.get('count'))!=(name,count):
            raise Stop('请先按原材料和原上限续跑，保留中断位置')
        if not isinstance(data.get('rows'),list) or len(data['rows'])>count:
            raise Stop('材料批次记录异常')
        check_mode(data,travel)
        return data
    visited,blocked=cooling(data),recent_blocks(data)
    # Older sessions stored failed stops alongside arrivals. Only migrate
    # the last batch when the recorded failure and its timestamp agree.
    if 'blocked' not in data:
        confirmed=trip.receipts()
        for row in data.get('rows',[]):
            key=row.get('target')
            if key in visited and key not in confirmed and row.get('phase') in ('受阻','位置变化'):
                blocked[key]=visited.pop(key)
    return dict(name=name,count=count,phase='走访中',rows=[],visited=visited,blocked=blocked,
                **({'travel':True} if travel else {}))


def pending_ticket(data,last):
    active=data.get('active')
    old=data.get('prior_ticket')
    if active and old and last.get('target')==active and last.get('ticket')==old:return old
    return data.get('ticket')


def can_resume(at,f,m,last,previous):
    return f.distance(m)<=420 or trip.transit.resumable(at,f,m,last,previous)


def park_options(at,name,skip):
    # Prefer previously observed pickups. Other park points remain exploratory.
    order=('MT1106001','MT1106016','MT1106013')
    targets=[p for p in mm.overlay(at).values() if p.name==name and p.id not in skip
             and trip.transit.available(at,p) and p.z is not None and abs(p.z-32115)<90]
    return sorted(targets,key=lambda p:(order.index(p.id) if p.id in order else len(order),p.id))


def park_first(at,data,skip,f):
    from city_entry import Journey,PARK,GATES
    options=park_options(at,data['name'],skip)
    key=data.get('entry_target')
    if ('entry_target' in data)!=('street_leg' in data):
        raise Stop('公园入口断点不完整')
    if key is not None:
        options=[p for p in options if p.id==key]
        if not options:raise Stop('原公园采集点已变化、受阻或仍在冷却')
    if not options:return None,None
    m=options[0]
    if not key and (trip.transit.park(at,f,m) or (4810<=f.x<=4960 and 785<=f.y<=920)):
        return m,None
    if not trip.transit.park(at,ch.point(*GATES[PARK][3]),m):
        raise Stop('未核实公园入口到材料点的原有通路')
    context=[data['name'],data['count'],m.id,m.x,m.y,m.z,mm.DIGEST,data.get('entry_ticket')]
    return m,Journey(at,PARK,data,context)


def check_mode(data,travel):
    if data.get('travel',False) is not travel:
        raise Stop('请按原批次的跨区选项续跑')
    if 'street_leg' in data or 'entry_target' in data:
        if (not travel or data['rows'] or data.get('active') or not data.get('entry_ticket')
                or not data.get('entry_target') or 'street_result' in data):
            raise Stop('公园跨区断点与批次状态不符')


def local_options(at,f,name,skip,reach,travel):
    if not travel:return candidates(at,f,name,skip,reach)
    return [p for p in park_options(at,name,skip) if f.distance(p)<=reach]


def reach_park(c,at,data,skip,f,ticket,save):
    data.setdefault('entry_ticket',ticket)
    m,journey=park_first(at,data,skip,f)
    if journey is None:return m
    data.update(ticket=ticket,entry_target=m.id)
    def guard():
        if (data['rows'] or data.get('active') or data.get('entry_target')!=m.id
                or trip.target(at,m.id)!=m or m.id in cooling(data) or m.id in recent_blocks(data)):
            raise Stop('采集目标变化，暂停跨区')
    g=journey.run(c,at,ticket,guard,save)
    if not trip.transit.park(at,g,m):raise Stop('未接入公园采集路线')
    journey.finish()
    data.pop('entry_target')
    return m


def preview(at,name,count,*,travel=False):
    validate(name,count)
    data=current(name,count,travel=travel)
    street=dict(phase='local',inputs=0,verified=False)
    last=collection.load('上次定位')
    x,y=last.get('x'),last.get('y')
    next_ids=[]
    if all(type(v) in (float,int) and math.isfinite(v) for v in (x,y)) and 0<=x<6144 and 0<=y<4096:
        f=ch.point(x,y)
        skipped=set(cooling(data))|set(recent_blocks(data))|{r['target'] for r in data['rows']}
        for i in range(len(data['rows']),count):
            active=data.get('active') if i==len(data['rows']) else None
            if active:
                target=trip.target(at,active)
                prior=trip.saved()
                if target.name!=name or active in skipped or not can_resume(
                        at,f,target,prior,pending_ticket(data,prior)):break
            elif travel and not i:
                target,journey=park_first(at,data,skipped,f)
                if target is None:
                    street['phase']='unavailable'
                    break
                if journey:street=journey.preview(f)
            else:
                options=local_options(at,f,name,skipped,95 if i else 420,travel)
                if not options:break
                target=options[0]
            skipped.add(target.id)
            next_ids.append(target.id)
            f=ch.point(target.x,target.y)
    return dict(material=name,count=count,choices=next_ids,preview=True,previous=len(data['rows']),
                active=data.get('active'),**(dict(street=street) if travel else {}),
                action='只读预览，执行时按实时位置重排')


def complete(data,ticket):
    rows=data.get('rows',[])
    return bool('street_leg' not in data and 'entry_target' not in data and data.get('ticket')==ticket and data.get('phase')=='批次结束' and rows
                and len(rows)==data['count']==len({r['target'] for r in rows})
                and all(r['name']==data['name'] and r.get('ticket') and
                        trip.complete(r,r['target'],r['ticket']) for r in rows))


def street_encounter(a):
    from vision import words
    if not ch.hud(a):return False
    text=''.join(w.s for w in words(a,(0,210,605,395),1.65) if w.score>=.8)
    return bool(re.fullmatch(r'击败所有敌人[：:]?[012]/3',text.replace(' ','')))


def defend_street(c,data,save):
    prior=trip.saved()
    here=prior.get('last')
    if (data.get('defense') or prior.get('phase')!='寻路' or not prior.get('street_reached')
            or not prior.get('transit') or not data.get('active') or data['active']!=prior.get('target')
            or prior.get('ticket')!=pending_ticket(data,prior)
            or not isinstance(here,list) or len(here)!=2 or
            not (4680<=here[0]<=4780 and 420<=here[1]<=680)):
        raise Stop('未核实本批街道遇敌位置或本批已防卫，未输出')
    a=c.grab()
    c.hold(.22)
    b=c.grab()
    if np.array_equal(a,b) or not (street_encounter(a) and street_encounter(b)):
        raise Stop('未连续确认街道三敌战斗，未输出')
    data['defense']=dict(phase='已开始',at=here,target=data['active'])
    save()
    ch.combat(c,strict=True)
    data['defense']['phase']='已返回探索'
    save()


def run(c,at,name,count,ticket,*,defend=False,travel=False):
    validate(name,count)
    data=current(name,count,travel=travel)
    rows=data['rows']
    def save():
        store.write_json(store.WORLD/(FILE+'.json'),data)
    c.begin()
    while len(rows)<count:
        try:f=ch.position(c,walk_only=True)
        except ch.Encounter:
            if defend is not True:raise
            defend_street(c,data,save)
            continue
        skip=set(cooling(data))|set(recent_blocks(data))|{r['target'] for r in rows}
        old=data.get('active')
        previous=None
        if old:
            last=trip.saved()
            previous=pending_ticket(data,last)
            if (last.get('target')==old and last.get('ticket')==previous
                    and last.get('phase') in ('已靠近','入账已核实','位置变化','受阻')):
                record_stop(data,last)
                save()
                if last['phase'] in ('受阻','位置变化'):break
                continue
            m=trip.target(at,old)
            if m.name!=name or old in skip:break
            if not can_resume(at,f,m,last,previous):
                raise Stop('未确认原材料路线，保留批次并停止')
        elif travel and not rows:
            m=reach_park(c,at,data,skip,f,ticket,save)
            if m is None:break
        else:
            options=local_options(at,f,name,skip,95 if rows else 420,travel)
            if not options:break
            m=options[0]
        if previous and previous!=ticket:data['prior_ticket']=previous
        else:data.pop('prior_ticket',None)
        data.update(ticket=ticket,active=m.id)
        save()
        try:trip.run(c,at,m.id,ticket,resume_ticket=previous)
        except ch.Encounter:
            if defend is not True:raise
            defend_street(c,data,save)
            continue
        result=trip.saved()
        if (result.get('target')!=m.id or result.get('ticket')!=ticket or result.get('name')!=name or
                result.get('phase') not in ('已靠近','入账已核实','位置变化','受阻')):
            raise Stop('材料走访结果与本批不符，未继续')
        record_stop(data,result)
        save()
        if result['phase'] in ('位置变化','受阻'):break
        if len(rows)<count:c.hold(.7)
    data.pop('active',None)
    data.pop('prior_ticket',None)
    hits=sum(trip.complete(r,r['target'],r['ticket']) for r in rows)
    data.update(ticket=ticket,phase='批次结束',verified_count=hits,
                reached=sum(r['phase'] in ('已靠近','入账已核实') for r in rows))
    save()
    return f"{name} 计划 {count} 处，走近 {data['reached']} 处，核实入账 {hits} 份。未按 F"
