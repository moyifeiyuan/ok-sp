"""Plan short local walks for one material, re-ranking after each visited point."""
import math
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


def current(name,count):
    data=collection.load(FILE)
    if data and data.get('phase')=='走访中':
        if (data.get('name'),data.get('count'))!=(name,count):
            raise Stop('请先按原材料和原上限续跑，保留中断位置')
        if not isinstance(data.get('rows'),list) or len(data['rows'])>count:
            raise Stop('材料批次记录异常')
        return data
    return dict(name=name,count=count,phase='走访中',rows=[],visited=cooling(data))


def preview(at,name,count):
    validate(name,count)
    data=current(name,count)
    last=collection.load('上次定位')
    x,y=last.get('x'),last.get('y')
    next_ids=[]
    if all(type(v) in (float,int) and math.isfinite(v) for v in (x,y)) and 0<=x<6144 and 0<=y<4096:
        f=ch.point(x,y)
        skipped=set(cooling(data))|{r['target'] for r in data['rows']}
        for i in range(len(data['rows']),count):
            options=candidates(at,f,name,skipped,95 if i else 420)
            if not options:break
            target=options[0]
            skipped.add(target.id)
            next_ids.append(target.id)
            f=ch.point(target.x,target.y)
    return dict(material=name,count=count,choices=next_ids,preview=True,previous=len(data['rows']),
                action='只读预览，执行时按实时位置重排')


def complete(data,ticket):
    rows=data.get('rows',[])
    return bool(data.get('ticket')==ticket and data.get('phase')=='批次结束' and rows
                and len(rows)==data['count']==len({r['target'] for r in rows})
                and all(r['name']==data['name'] and r.get('ticket') and
                        trip.complete(r,r['target'],r['ticket']) for r in rows))


def run(c,at,name,count,ticket):
    validate(name,count)
    data=current(name,count)
    rows=data['rows']
    def save():
        store.write_json(store.WORLD/(FILE+'.json'),data)
    c.begin()
    while len(rows)<count:
        f=ch.position(c,walk_only=True)
        skip=set(cooling(data))|{r['target'] for r in rows}
        old=data.get('active')
        if old:
            last=trip.saved()
            if (last.get('target')==old and last.get('ticket')==data.get('ticket')
                    and last.get('phase') in ('已靠近','入账已核实','位置变化','受阻')):
                rows.append(last)
                data['visited'][old]=time.time()
                data.pop('active')
                save()
                continue
            m=trip.target(at,old)
            if m.name!=name or old in skip or f.distance(m)>420:break
        else:
            options=candidates(at,f,name,skip,95 if rows else 420)
            if not options:break
            m=options[0]
        data.update(ticket=ticket,active=m.id)
        save()
        trip.run(c,at,m.id,ticket)
        result=trip.saved()
        if (result.get('target')!=m.id or result.get('ticket')!=ticket or result.get('name')!=name or
                result.get('phase') not in ('已靠近','入账已核实','位置变化','受阻')):
            raise Stop('材料走访结果与本批不符，未继续')
        rows.append(result)
        data['visited']=cooling(data)
        data['visited'][m.id]=time.time()
        data.pop('active')
        save()
        if result['phase'] in ('位置变化','受阻'):break
        if len(rows)<count:c.hold(.7)
    data.pop('active',None)
    hits=sum(trip.complete(r,r['target'],r['ticket']) for r in rows)
    data.update(ticket=ticket,phase='批次结束',verified_count=hits,
                reached=sum(r['phase'] in ('已靠近','入账已核实') for r in rows))
    save()
    return f"{name} 计划 {count} 处，走近 {data['reached']} 处，核实入账 {hits} 份。未按 F"
