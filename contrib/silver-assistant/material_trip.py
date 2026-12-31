"""One bounded background visit. Observe automatic pickups. Never issue an interaction."""
import json
import os
import tempfile
import math
import time

from collections import deque

import cv2
import numpy as np
import atlas_store as store
from client import Stop
import chest_run as ch
import material_map as mm
import material_transit as transit
import oksp_chest as ui
from oksp_receipt import LocalOCR
from vision import exploring

FILE = '材料走访.json'


def target(at, key):
    if type(key)!=str or not key.startswith('MT'):
        raise ValueError('请选择突破材料点')
    m=mm.overlay(at).get(key)
    if not m or m.name not in mm.KINDS[2:] or m.uncertain or m.item!='material':
        raise ValueError('仅支持已导入且通过高度筛选的突破材料点')
    return m


def passage(at,f,m):
    # Leave the lockbox alcove via the user's local approach in reverse.
    # Only the contiguous, previously surveyed corridor is eligible.
    from atlas_actions import path_for
    lock=at.db.get('SP2471')
    if not lock or lock.item!='chest_safe' or lock.dist(3687,527)>5 or f.distance(m)<85:
        return []
    if not (3647<=f.x<=3697 and 489<=f.y<=537):return []
    path=store.WORLD/'途经点'/'SP2471.json'
    if not path.is_file():return []
    if path.resolve()!=path or path.stat().st_size>4096:raise Stop('锁箱返回路线异常')
    rows=path_for(lock,json.loads(path.read_bytes()))[:-1][::-1]
    if not rows or rows[0].dist(lock.x,lock.y)>14:return []
    points=[]
    for row in rows:
        if not (3645<=row.x<=3696 and 472<=row.y<=533):break
        points.append(ch.point(row.x,row.y))
        if row.y<485:break
    if not points or points[-1].y>=485:return []
    gap,i=min((f.distance(p),i) for i,p in enumerate(points))
    line=points[i:]
    if gap>13 or any(a.distance(b)>16 for a,b in zip(line,line[1:])):return []
    if ch.paths.obstructed(f,line,ch.paths.failed()):raise Stop('原路出口受阻，未穿墙寻路')
    # Midway through a segment, continue forward rather than turning around
    # toward the nearest centre. At the gateway aim along the corridor.
    if len(line)>=2:
        p,q=line[:2]
        dx,dy=q.x-p.x,q.y-p.y
        if (f.x-p.x)*dx+(f.y-p.y)*dy>0 and abs((f.x-p.x)*dy-(f.y-p.y)*dx)<4*math.hypot(dx,dy):
            line=line[1:]
    if len(line)==2 and 3655<=f.x<=3661 and 494<=f.y<=501 and 490<=line[0].y<=495:
        line=line[1:]
    return line


def garden(at,f,m):
    # Same garden, different targets. Reuse only the street prefix, never
    # the puzzle action or its checkpoint. Stop at the nearest shared bend.
    from atlas_actions import path_for
    grid=at.db.get('SP2274')
    if not grid or grid.item!='explore_grid' or grid.dist(3903,587)>5:return []
    if not (3850<=f.x<3883 and 522<=f.y<622 and m.dist(3910,634)<16):return []
    path=store.WORLD/'途经点'/'SP2274.json'
    if not path.is_file():return []
    if path.resolve()!=path or path.stat().st_size>4096:raise Stop('庭院街道记录异常')
    points=path_for(grid,json.loads(path.read_bytes()))[:-1]
    if not points:return []
    end=min(range(len(points)),key=lambda j:m.dist(points[j].x,points[j].y))
    if m.dist(points[end].x,points[end].y)>21:return []
    line=[ch.point(q.x,q.y) for q in points[:end+1] if q.y>f.y+4]
    if not line or any(not(3850<=q.x<=3920 and 525<=q.y<=640) for q in line):return []
    if any(a.distance(b)>58 for a,b in zip([f]+line,line)):return []
    if ch.paths.obstructed(f,line,ch.paths.failed()):return []
    return line


def east_street(at,f,m):
    # A facade separates the garden from the east street. Do not keep
    # trying the horizontal shortcut after a collision on that facade.
    grid=at.db.get('SP2274')
    if (not grid or grid.item!='explore_grid' or grid.dist(3903,587)>5
            or not (3930<=f.x<=3973 and 450<=f.y<=617 and m.dist(4317,615)<10)):
        return []
    blocks=ch.paths.failed()
    if not any(3972<=p['x']<=3998 and 510<=p['y']<=630 for p in blocks):return []
    turns=[(3944,583),(3959,555),(3960,515),(3960,483),(3960,457)]
    line=[ch.point(x,y) for x,y in turns if y<f.y-4]
    line.extend(ch.point(x,y) for x,y in ((3992,451),(4040,449),(4090,448),(4135,449),
                                          (4185,451),(4230,452),(4275,453),(4325,454)))
    if any(a.distance(b)>60 for a,b in zip([f]+line,line)) or ch.paths.obstructed(f,line,blocks):return []
    return line


STAIRS=((4569,512),(4576,519),(4581,527),(4583,539),(4586,549))
GARDEN_IDS=('MT1103010','MT1103011')


def courtyard_stairs(at,f,m):
    # The garden has a west alley, a lower planter and a curved stair.
    # A collision projected from below the railing can overlap the stairs
    # on the map. Only probe this different approach from the street side.
    ref=at.db.get('SP2439')
    if (m.id not in GARDEN_IDS or not ref or ref.dist(4560,559)>4 or m.dist(4584,579)>15
            or not (4494<=f.x<=4551 and 493<=f.y<=587)):return []
    if f.x>4510 and f.y>531:return []
    prefix=[]
    if f.x<4512:
        if f.y>554:prefix.append((4504,549))
        if f.y>526:prefix.append((4506,522))
    elif f.y>524:prefix.append((4543,505))
    line=prefix+[(x,y) for x,y in [(4528,516),(4548,514)] if x>f.x+4]
    via=[ch.point(*p) for p in line]
    if via and ch.paths.obstructed(f,via,ch.paths.failed()):return []
    stairs=[ch.point(*p) for p in STAIRS]
    blocked=[r for r in ch.paths.failed() if r.get('kind')=='fight' or
             r.get('id') not in GARDEN_IDS or
             not (4560<=r['x']<=4590 and 508<=r['y']<=534)]
    start=via[-1] if via else f
    if any(a.distance(b)>39 for a,b in zip([f]+via+stairs,via+stairs)):return []
    if ch.paths.obstructed(start,stairs,blocked):return []
    return via+stairs


def approach(at,f,m,*,allow_stairs=True):
    import material_path
    known=passage(at,f,m) or garden(at,f,m) or east_street(at,f,m)
    if allow_stairs and not known:known=courtyard_stairs(at,f,m) or transit.park(at,f,m) or transit.path(at,f,m)
    if known:return known
    if allow_stairs and m.id in GARDEN_IDS and (f.x<4494 or f.y<493):
        entry=ch.point(4548,514)
        tail=courtyard_stairs(at,entry,m)
        if tail:
            blocks=ch.paths.failed()
            prefix=material_path.plan(f,entry) or ch.paths.plan(f,entry,blocks)
            if (prefix and prefix[-1]==entry and not ch.paths.obstructed(f,prefix,blocks)
                    and ch.paths.length(f,prefix+tail+[m])<=600):
                return prefix+tail
    line=material_path.plan(f,m)
    return line[:-1] if len(line)>1 else []


def preview(at, key):
    info=mm.catalog(at)
    if not key:
        return info
    m=target(at,key)
    info.update(target=key,name=m.name,interacted=False,action='仅后台走近并读取自动拾取提示')
    path=store.WORLD/'上次定位.json'
    if path.exists():
        fix=json.loads(path.read_bytes())
        x,y=fix.get('x'),fix.get('y')
        if all(type(n) in (int,float) and math.isfinite(n) for n in (x,y)) and 0<=x<6144 and 0<=y<4096:
            f=ch.point(x,y)
            start=approach(at,f,m) if f.distance(m)<=420 else []
            line=start+ch.itinerary(start[-1] if start else f,m,ch.paths.failed()) if f.distance(m)<=420 else []
            info.update(distance=round(f.distance(m),2),last_fix_at=fix.get('at'),
                        route=[[p.x,p.y] for p in line])
    return info


def saved():
    path=store.WORLD/FILE
    if not path.exists():return {}
    data=json.loads(path.read_bytes())
    if not isinstance(data,dict):raise Stop('原材料路线异常，保留记录')
    return data


class LastSteps:
    # Sample the item strip and HUD anchors only, including while a key is down.
    # The capture thread never runs OCR, writes files or waits on the task.
    areas=((1625,390,1880,620),(1729,1011,1879,1062),(32,1001,177,1060),(32,139,118,225))

    def __init__(self):
        self.samples=deque(maxlen=14)
        self.next_at=0

    def __call__(self,bgra,stamp):
        if stamp<self.next_at:return
        self.next_at=stamp+.18
        h,w=bgra.shape[:2]
        def crop(x,y,r,b):
            piece=bgra[round(y*h/1080):round(b*h/1080),round(x*w/1920):round(r*w/1920),:3]
            return cv2.resize(piece,(r-x,b-y))
        self.samples.append((stamp,[crop(*a) for a in self.areas]))

    def tail(self,now):
        for stamp,parts in self.samples:
            if 0<=now-stamp<2.6:
                frame=np.zeros((1080,1920,3),np.uint8)
                for (x,y,r,b),part in zip(self.areas,parts):
                    frame[y:b,x:r]=part
                yield frame


def read_pair(frames,name,ocr,empty,early=()):
    # Only the exact named material can qualify. An F prompt is not a receipt.
    prompt=None
    votes=0
    quantity=None
    conflict=False
    seen=[]
    for a in frames:
        if not exploring(a) or any(np.array_equal(a[:960],b[:960]) for b in seen):continue
        seen.append(a)
        show=ui.read_items(a,ocr)
        if show.kind==ui.SHOWN:
            rows=[n for label,n in show.rows if label==name]
            if rows:
                if len(rows)!=1 or type(rows[0]) is not int or rows[0]!=1:conflict=True
                else:
                    votes+=1
                    quantity=rows[0]
    if len(seen)>=2:
        a,b=(ui.read_prompt(f,ocr) for f in seen[-2:])
        if a==b and a.kind==ui.OTHER and a.key=='F' and a.text==name:prompt=a.text
    # Never count the same item strip twice across a WGC snapshot and a grab.
    earlier=0
    if empty:
        x,y,r,b=ui.ITEMS
        strips=[a[y:b,x:r] for a in seen]
        for a in early:
            strip=a[y:b,x:r]
            if not exploring(a) or any(np.array_equal(strip,k) for k in strips):continue
            strips.append(strip.copy())
            show=ui.read_items(a,ocr)
            if show.kind==ui.SHOWN:
                items=[n for label,n in show.rows if label==name]
                if items and (items!=[1] or type(items[0]) is not int):conflict=True
                elif items:
                    earlier+=1
                    quantity=1
    votes+=earlier
    verified=bool(empty and votes>=2 and not conflict and not prompt)
    return dict(prompt=prompt,distinct=len(seen),votes=votes,early_votes=earlier,verified=verified,
                quantity=quantity if verified else 0,interacted=False)


def complete(d,key,ticket):
    return bool(d.get('ticket')==ticket and d.get('target')==key and d.get('phase')=='入账已核实'
                and d.get('verified') is True and d.get('quantity')==1 and d.get('votes',0)>=2)


def receipts():
    path=store.WORLD/'材料入账.json'
    if not path.exists():return {}
    if path.resolve()!=path or path.stat().st_size>512000:raise Stop('材料入账记录异常')
    data=json.loads(path.read_bytes())
    if not isinstance(data,dict):raise Stop('材料入账记录格式异常')
    return data


def remember_receipt(d):
    # Keep only the latest verified visit per marker. Never infer bag
    # quantities by accumulating repeat runs or by counting OCR frames.
    key=d.get('target')
    if (not key or not d.get('ticket') or not complete(d,key,d['ticket'])
            or d.get('baseline_clear') is not True or d.get('prompt')
            or type(d.get('at')) not in (int,float) or not math.isfinite(d['at'])):return False
    rows=receipts()
    prior=rows.get(key)
    if prior and prior['at']>=d['at']:return False
    rows[key]={n:d[n] for n in ('ticket','at','name','votes','quantity')}
    store.write_json(store.WORLD/'材料入账.json',rows)
    return True


def archive(frames,early,key,ticket):
    # One bounded, local-only set of item-strip crops for diagnosing misses.
    # Do not save game, desktop or chat frames.
    path=store.WORLD/'材料栏复核.npz'
    x,y,r,b=ui.ITEMS
    strips=np.stack([a[y:b,x:r] for a in [*early,*frames]])
    handle=tempfile.NamedTemporaryFile(dir=store.WORLD,delete=False)
    try:
        with handle:
            np.savez_compressed(handle,strip=strips,target=key,ticket=ticket,early=len(early))
        os.replace(handle.name,path)
    finally:
        if os.path.exists(handle.name):os.unlink(handle.name)


def run(c,at,key,ticket,*,resume_ticket=None):
    m=target(at,key)
    prior=saved()
    if prior.get('ticket')==ticket and prior.get('target')==key and prior.get('phase') in ('已靠近','入账已核实'):
        raise Stop('本次已经到访，未重复走近')
    c.begin()
    f=ch.position(c,walk_only=True)
    if f.distance(m)>420 and not transit.resumable(at,f,m,prior,resume_ticket or ticket):
        raise Stop('材料距离超过 420 地图像素，未走位')
    ocr=LocalOCR()
    before=c.grab()
    if not exploring(before):raise Stop('未核实大世界画面，未走位')
    first=ui.read_items(before,ocr)
    c.hold(.18)
    second=c.grab()
    if not exploring(second):raise Stop('出发前画面变化，未走位')
    empty=(first.kind==ui.NONE and not np.array_equal(before[:960],second[:960])
           and ui.read_items(second,ocr).kind==ui.NONE)
    if not empty:
        for _ in range(3):
            c.hold(.32)
            a=c.grab()
            if not exploring(a):raise Stop('出发前大世界画面消失')
            first=ui.read_items(a,ocr)
            if first.kind!=ui.NONE:continue
            c.hold(.22)
            b=c.grab()
            if exploring(b) and not np.array_equal(a[:960],b[:960]) and ui.read_items(b,ocr).kind==ui.NONE:
                empty=True
                break
    d=dict(mode='material',phase='寻路',ticket=ticket,target=key,name=m.name,steps=0,
           reroutes=0,interacted=False,verified=False,baseline_clear=empty,start=[f.x,f.y],last=[f.x,f.y])
    if prior.get('target')==key and prior.get('phase')=='寻路':
        d['resumed_from']=prior.get('ticket')
        if prior.get('ticket') in (ticket,resume_ticket or ticket):
            if prior.get('transit'):
                d.update(transit=True,start=prior['start'],street_reached=bool(prior.get('street_reached')))
                level=prior.get('road_stage',0)
                if type(level)==int and 0<level<=len(transit.MILESTONES):d['road_stage']=level
            d['steps']=prior['steps']
            d['reroutes']=prior.get('reroutes',0)
            d['target_reroutes']=prior.get('target_reroutes',0)
    ch.checkpoint(d)
    source=getattr(c,'frames',None)
    sampler=LastSteps()
    if source is not None:source.subscribe(sampler)
    try:
        while True:
            # After descending, an overhead shortcut can send the player
            # into a wall on the wrong floor. Rejoin only a clear lower road.
            if d.get('transit') and d.get('street_reached') and f.y<717:
                line=transit.path(at,f,m)
                if not line:raise ch.Blocked('下层街道受阻或偏离已验证路段，未改走桥面')
            else:
                line=approach(at,f,m,allow_stairs=not d.get('target_reroutes',0))
            if not line:break
            c.log('使用本机通路或连续障碍绕行方案')
            d['exit_points']=len(line)
            try:
                if transit.available(at,m) and line==transit.path(at,f,m):
                    d['transit']=True
                    ch.checkpoint(d)
                    n=max(0,len(line)-len(transit.STREET))
                    if n:
                        f=ch.follow(c,m,f,d,line[:n],precise=True)
                        line=line[n:]
                        if f.distance(ch.point(*transit.DESCENT[-1]))<=4:
                            d['street_reached']=True
                            ch.checkpoint(d)
                    while len(line)>1:
                        exact=transit.landing(line[0])
                        stop=1
                        while (stop<len(line)-1 and transit.landing(line[stop])==exact
                               and ch.paths.xy(line[stop-1]) not in transit.MILESTONES):stop+=1
                        f=ch.follow(c,m,f,d,line[:stop],precise=exact)
                        transit.credit(d,f,line[stop-1])
                        ch.checkpoint(d)
                        line=line[stop:]
                stairs=m.id in GARDEN_IDS and tuple((p.x,p.y) for p in line[-len(STAIRS):])==STAIRS
                precise=len(STAIRS)+1 if stairs else 1
                if len(line)>(10 if stairs else 8) and line!=transit.park(at,f,m):
                    f=ch.follow(c,m,f,d,line[:-precise])
                    line=line[-precise:]
                f=ch.follow(c,m,f,d,line,precise=True)
            except ch.Collision as exc:
                ch.paths.remember_wall(exc.f,exc.goal,key,target=m)
                if d.get('target_reroutes',0)>=2:raise ch.Blocked('改道两次后通路仍受阻') from exc
                f=ch.position(c,exc.f,walk_only=True)
                d.update(last=[f.x,f.y],leg=None,trail=[],reroutes=d['reroutes']+1,
                         target_reroutes=d.get('target_reroutes',0)+1)
                ch.checkpoint(d)
                continue
            if f.distance(line[-1])>4:raise ch.Blocked('未确认街口位置')
            break
        end=ch.travel(c,m,f,d)
    except ch.Blocked as e:
        d.update(phase='受阻',reason=str(e))
        ch.checkpoint(d)
        return key+' 暂时受阻，未标记采集。'+str(e)
    finally:
        if source is not None:source.unsubscribe(sampler)
    arrival=time.monotonic()
    if end.distance(m)>5.6:raise Stop('路线终点偏差过大，未标记采集')
    frames=[c.grab()]
    # The 5.6px stopping radius for chests can fall outside the pickup area.
    # One small step at a time, never chase a missed position through a hedge.
    for _ in range(2):
        gap=end.distance(m)
        if gap<=1.85 or d['steps']>=ch.material_limit(d) or not exploring(frames[-1]):break
        if ui.read_items(frames[-1],ocr).kind==ui.SHOWN:break
        c.walk(end.direction(m),max(.09,min(.22,(gap-.8)/16)))
        d['steps']+=1
        frames.append(c.grab())
        fresh=ch.position(c,end,walk_only=True)
        if fresh.distance(end)>6 or fresh.distance(m)>5.6:raise Stop('近处位置变化，未继续移动')
        end=fresh
        if gap-end.distance(m)<.65:break
    d.update(phase='已靠近',last=[end.x,end.y],distance=round(end.distance(m),2))
    ch.checkpoint(d)
    for wait in (.15,.22,.29,.38,.42,.44):
        c.hold(wait)
        frames.append(c.grab())
    stable=ch.position(c,end,walk_only=True)
    if stable.distance(end)>2 or stable.distance(m)>5.6:
        c.hold(.24)
        check=ch.position(c,stable,walk_only=True)
        if check.distance(stable)>1.35 or check.distance(m)>5.6 or stable.distance(m)>5.6:
            d.update(phase='位置变化',last=[check.x,check.y],verified=False)
            ch.checkpoint(d)
            return key+' 材料点附近位置不稳定，未核实拾取'
        stable=check
    early=list(sampler.tail(arrival))
    archive(frames,early,key,ticket)
    d.update(read_pair(frames,m.name,ocr,empty,early),at=time.time(),
             last=[stable.x,stable.y],distance=round(stable.distance(m),2),sample_count=len(sampler.samples))
    if d['verified']:d['phase']='入账已核实'
    ch.checkpoint(d)
    if d['verified']:
        remember_receipt(d)
        return m.name+' × 1，连续画面核实入账'
    return f"{key} 已靠近{m.name}，距离 {d['distance']} 地图像素，未核实拾取。未按 F"
