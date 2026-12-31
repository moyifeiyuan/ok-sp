"""Walk from the street graph to a supported viewpoint and back. No input or F here."""
from functools import lru_cache
from io import BytesIO
import hashlib,math
import cv2
import numpy as np
import atlas_store as st
import chest_run as ch
import city_routes as city
import city_stairs as stairs
import city_approach as trial
import city_view as view
import grid_carry as gc
import grid_lane as lane
from client import Stop
from growth import ensure

FILE='city-box-v1.npz'
DIGEST='555e5a16192a2a28ab30f1a30686d02c9a2d612a4964f5a7e10598e0e0e60fed'
EXIT=6


class Approach:
    def __init__(self,key,origin,h,goal,cost,pred):
        self.key=key
        self.x,self.y,self.z=map(float,origin)
        self.cost=cost
        self.pred=pred
        self.goal=goal
        feet=h!=-32768
        self.area=gc.Chart(np.where(feet,h.astype(np.int32)+32768,-1),feet,feet,~feet,
                           origin[:2],len(h)//2,0,.512)
        self.base=self.z-327.68
        self.anchors={}
        self.plane=None

    def matches(self,m):
        return (m and m.id==self.key and m.item=='chest_white' and m.floor=='surface'
                and m.walkable and not m.access and not m.uncertain and m.unlock_marker is False
                and (m.x,m.y,m.z)==(self.x,self.y,self.z))

    def local(self,walls):
        a=self.area
        valid=a.feet.copy()
        for w in walls:
            valid&=~a.spot((w['x'],w['y']),w.get('radius',11)+.8)
        return a,valid,cv2.distanceTransform(valid.astype(np.uint8),cv2.DIST_L2,5)>1.45

    def row(self,p,tag):
        a=self.area
        return [float(a.x[p]),float(a.y[p]),round(self.base+int(a.h[p])/100,3),tag]

    def entrances(self,graph):
        if not self.anchors:
            radius,limit,step=(91,300,21) if self.plane else (61,430,28)
            for i,d in graph.anchors((self.x,self.y),radius):
                q=lane.cell(self.area,*graph.p[i,:2])
                if (lane.inside(self.area,q) and self.cost[q]<limit and abs(graph.p[i,2]-self.row(q,4)[2])<step):
                    self.anchors[i]=float(self.cost[q])*.512
        return self.anchors

    def trace(self,src,safe):
        a=self.area
        p=lane.cell(a,*src[:2])
        if not lane.inside(a,p) or not safe[p] or not np.isfinite(self.cost[p]):return
        if abs(src[2]-self.row(p,4)[2])>=28:return
        line=[self.row(p,4)]
        while not self.goal[p]:
            ix=int(self.pred[p])
            if not 0<=ix<self.goal.size or len(line)>440:return
            p=divmod(ix,self.goal.shape[1])
            if not safe[p]:return
            line.append(self.row(p,4))
        return line

    def near(self,f):
        a=self.area
        q=lane.cell(a,f.x,f.y)
        if not lane.inside(a,q) or not a.feet[q] or abs(self.row(q,4)[2]-self.z)>48:return False
        return bool(math.hypot(f.x-self.x,f.y-self.y)<4.85 and (self.goal&a.spot((f.x,f.y),1.35)).any())

    def prompt_site(self,f):
        # A stationary interaction is possible from the edge of the
        # walkable area. Never use this mask to depart or propose a step.
        if self.plane or math.hypot(f.x-self.x,f.y-self.y)>=5.8:return False
        a=self.area
        # The same stationary fix can round to opposite sides of a cell.
        # Reject a second elevation anywhere within one grid pitch.
        cells=np.argwhere(a.feet&a.spot((f.x,f.y),a.pitch))
        return bool(len(cells) and all(abs(self.row(tuple(q),4)[2]-self.z)<=18. for q in cells)
                    and (self.goal&a.spot((f.x,f.y),2.65)).any())

    def depart(self,f,walls):
        a,valid,safe=self.local(walls)
        start=lane.cell(a,f.x,f.y)
        ensure(self.near(f) and safe[start],'箱前断点不在同层可站立范围')
        graph=city.network()
        anchors=self.entrances(graph)
        targets={}
        for i in anchors:
            q=lane.cell(a,*graph.p[i,:2])
            if safe[q] and not city.blocked((a.x[q],a.y[q]),graph.p[i],walls):targets.setdefault(q,i)
        src=np.zeros_like(safe);dst=src.copy()
        src[start]=True
        for q in targets:dst[q]=True
        path=gc.connect(a.h,safe,src,dst,a.flora,limit=45000)
        ensure(path,'无法从上一只宝箱回到街道')
        line=[[f.x,f.y,self.row(start,EXIT)[2],EXIT]]+[self.row(q,EXIT) for q in path]
        line.append([*graph.p[targets[path[-1]]].tolist(),EXIT])
        return line


@lru_cache(maxsize=1)
def _read(file,stamp,digest,rev,network):
    if file.resolve()!=file or not 0<stamp[0]<=4*1024*1024:return {}
    with file.open('rb') as fp:raw=fp.read(4*1024*1024+1)
    if hashlib.sha256(raw).hexdigest()!=digest:return {}
    with np.load(BytesIO(raw),allow_pickle=False) as src:
        if str(src['rev'])!=rev or str(src['graph'])!=network:return {}
        return {str(k):Approach(str(k),*args) for k,*args in zip(*(src[key] for key in
                ('ids','origins','height','goal','cost','pred')))}


def bank():
    try:
        file=st.BASE/FILE
        s=file.stat()
        original=_read(file,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),DIGEST,st.REV,city.DIGEST)
        return {**trial.supplement(DIGEST,Approach),**trial.load(DIGEST,Approach),**original} if original else {}
    except (OSError,KeyError,ValueError,RuntimeError):return {}


def context(target,source=None):
    instance=[DIGEST,target,source]
    if any(k in trial.load(DIGEST,Approach) for k in (target,source)):instance.append(trial.DIGEST)
    if any(k in trial.supplement(DIGEST,Approach) for k in (target,source)):instance.append(trial.EXTRA_DIGEST)
    return dict(instance=instance,street_box=target,source=source)


def arrive(road,target,walls):
    a,valid,safe=target.local(walls)
    overlap=0.
    for i,q in enumerate(road):
        p=lane.cell(a,*q[:2])
        if not lane.inside(a,p) or not safe[p] or abs(target.row(p,4)[2]-q[2])>=28:
            overlap=0.
            continue
        if i:
            prev=road[i-1]
            overlap=(overlap+math.dist(prev[:2],q[:2]) if lane.clear(a,safe,*prev[:2],*q[:2]) else 0.)
        if i and overlap<8:continue
        tail=target.trace(q,safe)
        if tail and len(tail)<380:return road[:i+1]+tail
    raise Stop('街道与箱前地形没有同层连续入口')


def plan(f,data,barriers,height,*,legacy=False):
    graph=city.network()
    charts=bank()
    target=charts.get(data['street_box'])
    ensure(target,'箱前地形与街道版本不匹配')
    walls=city.panels()+barriers
    links=stairs.links(DIGEST)
    prefix=[]
    start=(f.x,f.y)
    if data.get('source') and height is None:
        previous=charts.get(data['source'])
        ensure(previous and previous!=target,'上一站地形不匹配')
        if previous.key in links:
            prefix=stairs.leave(graph,f,walls,previous,links[previous.key],EXIT)
        else:prefix=previous.depart(f,walls)
        start=prefix[-1][:2]
        height=prefix[-1][2]
    ends=target.entrances(graph)
    road=None
    if target.plane:
        line=prefix+trial.enter(target,graph,start,height,barriers,walls,detour=not legacy and not prefix)
        ensure(not any(city.blocked(a,b,walls) for a,b in zip(line,line[1:])),'试探路线穿过障碍')
        return line
    if barriers and height is not None and not prefix:
        import city_bypass
        found=city_bypass.deviation(graph,start,ends,barriers,height,legacy=legacy)
        if found:road=found[0]
    if not road:
        try:road,_=graph.find(start,ends,barriers,height=height)
        except Stop:
            if target.key not in links:raise
            road=None
    line=prefix+(arrive(road,target,walls) if road else
                 stairs.enter(graph,start,height,barriers,walls,target,links[target.key],detour=not legacy and not prefix))
    ensure(not any(city.blocked(a,b,walls) for a,b in zip(line,line[1:])),'路线穿过已知门栏或受阻区域')
    return line


def bind(track,data,barriers):
    charts=bank()
    walls=city.panels()+barriers
    track.trial_entry=bool(charts[data['street_box']].plane)
    if track.p[0,3]==EXIT:
        track.trial_exit=bool(charts[data['source']].plane)
        track.exit_surface=charts[data['source']].local(walls)
    return charts[data['street_box']].local(walls)


def allowed(at,m,info,done,log):
    import collection as co
    if not (m and m.id in bank() and bank()[m.id].matches(m) and m.id not in log
            and not (st.WORLD/'开箱凭据'/(m.id+'.npz')).exists()
            and co.hold.permitted(at,m,info) and co.options(at,[m],done)):return False
    return not any(q.kind=='宝箱' and q.id!=m.id and q.floor==m.floor and q.dist(m.x,m.y)<24
                   for q in at.db.values())


def candidates(at,f,d):
    import collection as co,city_travel as ct
    done,log=st.progress(),co.load('开箱记录')
    charts=bank()
    info=d.get('isolation')
    leg=d.get('street_leg')
    source=next((k for k,v in charts.items() if done.get(k)=='已确认' and k in log and
                 v.matches(at.db.get(k)) and v.near(f)),None)
    if leg:
        source=leg['source']
        ensure(source is None or source in charts,'原街道出发点地形已变更')
    elif source in stairs.links(DIGEST) and source not in d.get('opened',[]):
        # A historic receipt alone does not prove we are upstairs this time.
        return []
    result=[]
    for k,v in charts.items():
        m=at.db.get(k)
        if leg and k!=d['target']:continue
        if k in d.get('opened',[]) or k in d.get('skipped',{}) or not allowed(at,m,info,done,log):continue
        data=context(k,source)
        try:
            previous=ct.read(m,data)
            if previous and not leg:continue
            if previous.get('phase')=='arrival':
                view.arrival(v,f,previous)
                record=dict(remaining=0.,distance=0.,phase='arrival',ground_px={},nodes=0,
                            local_trial_px=0.,local_estimated_px=0.)
            else:
                active,line,track=ct.start(f,m,data,previous)
                track.trial_entry=bool(v.plane)
                track.trial_exit=bool(source and charts[source].plane and track.p[0,3]==EXIT)
                try:track.locate(f)
                except Stop:
                    if not leg or not ct.return_key(track,active,f,city.panels()+active['walls']):raise
                record=dict(city.summary(line),**ct.collision_summary(track),**trial.describe(line,charts.get(source),v),
                            remaining=round(float(track.arc[-1])-track.cursor,2),
                            phase='resume' if previous else 'street')
        except Stop:
            if leg:raise
            continue
        result.append(dict(record,id=k,zone=m.zone,source=source,verified=False,inputs=0))
    # Finish same-level candidates before testing an unverified landing.
    result.sort(key=lambda row:(bool(row.get('stairs_probe_px')),bool(charts[row['id']].plane),
                                row['remaining'],row['id']))
    if leg:ensure(result,'原街道目标已变化，未更换宝箱')
    return result


def preview(at,report):
    import collection as co
    result=dict(verified=False,inputs=0,routes=[],mapped=len(bank()))
    if not report['can_start']:return result
    pos=co.load('上次定位')
    if not all(type(pos.get(k)) in (int,float) and math.isfinite(pos[k]) for k in ('x','y')):return result
    info=report['isolation']
    d=co.load(co.hold.NAME if info else '宝箱巡查')
    if d.get('phase') in co.hold.CLOSED:d={}
    if d.get('hook_road') or d.get('hook_leg') or d.get('hook_watch'):return result
    result['routes']=candidates(at,ch.point(pos['x'],pos['y']),dict(d,isolation=info))
    return result


def select(at,f,d):
    if d.get('hook_leg') or d.get('hook_watch'):return
    if not d.get('street_leg') and d.get('phase') in ('寻路','核对交互','暂停') and d.get('target'):return
    rows=candidates(at,f,d)
    if not rows:return
    row=rows[0]
    d['street_leg']=dict(target=row['id'],source=row['source'],digest=DIGEST)
    d['routes']=rows
    return at.db[row['id']]


def follow(c,at,m,f,d):
    import collection as co,city_travel as ct,field_runner,prism_task as prism
    leg=d['street_leg']
    ensure(leg['target']==m.id and leg['digest']==DIGEST,'宝箱路线版本变化')
    co.recheck(at,d,m)
    data=context(m.id,leg['source'])
    chart=bank()[m.id]
    prev=ct.read(m,data)
    profile=prism.profile()
    ensure(not prism.visible(c.grab(),profile),'正在持物，未启动街道收集')
    f=ct.fix(c,f)
    if prev.get('phase')=='arrival':
        return view.settle(c,m,chart,f,prev,data)
    ensure(field_runner.profile().is_file(),'跑图角色尚未标定')
    def guard():
        state=co.load(co.hold.NAME if d.get('isolation') else '宝箱巡查')
        ensure(state.get('ticket')==d['ticket'] and state.get('street_leg')==leg and
               state.get('phase')=='寻路' and state.get('target')==m.id and not state.get('pending')
               and state.get('isolation')==d.get('isolation') and state.get('opened')==d['opened'] and
               st.progress().get(m.id) not in (*ch.FINAL,'受阻'),'街道任务发生变化，暂停移动')
    return ct.drive(c,at,m,data,d['ticket'],f,profile,guard=guard)


def validate_leg(d,travel):
    leg=d.get('street_leg')
    if 'street_leg' not in d:return
    ensure(travel is not False and type(leg) is dict and set(leg)=={'target','source','digest'}
           and d.get('all_mode') is True and not d.get('safes') and d.get('ids')==[]
           and not d.get('hook_watch') and not d.get('hook_leg')
           and type(leg['target']) is str and leg['target']==d.get('target') and leg['target'] in bank() and leg['digest']==DIGEST
           and (leg['source'] is None or type(leg['source']) is str and leg['source'] in bank() and leg['source']!=leg['target'])
           and d.get('phase') in ('寻路','核对交互','核对奖励','待核验'),
           '街道宝箱断点未结束，需要原跨区参数和匹配地形')
