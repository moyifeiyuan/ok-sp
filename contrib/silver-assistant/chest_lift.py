"""Street entry, controlled ascent and local approach to an ordinary chest."""
from functools import lru_cache
import hashlib
import json

import atlas_store as st
import chest_run as ch
import chest_hook as bridge
import grid_lift
import special_approach as moves
import field_camera as cam
import field_runner
import npc_lanes
from client import Stop,np
from growth import ensure
from vision import exploring,Page,words,same_spot
from landmark_memory import describe,same_view
import math
from dataclasses import replace
import hook_step as hs
import chest_routes as paths


class Footway(hs.Surface):
    def __init__(self,row):
        super().__init__(row)
        # Prefer the centre of the walkable corridor over a shorter line along the edge.
        from collections import deque
        q=deque()
        self.width={}
        self.width_weight=1.3
        for p in self.cost:
            if any(t not in self.cost for t in self.neighbors(p)):
                self.width[p]=1
                q.append(p)
        while q:
            p=q.popleft()
            for t in self.neighbors(p):
                if t in self.cost and t not in self.width:
                    self.width[t]=self.width[p]+1
                    q.append(t)

    @staticmethod
    def neighbors(p):
        x,y=p
        return [(x+1,y),(x-1,y),(x,y+1),(x,y-1)]

    def distance(self,f):
        d=super().distance(f)
        if math.isfinite(d) and hasattr(self,'trigger'):
            gap=math.hypot(f.x-self.x,f.y-self.y)
            z=self.heights[self.cell(f.x,f.y)]/100
            if gap<self.trigger-.2 and abs(z-self.z)<75:return 0.
            return max(self.pitch,d)
        return d

    def prepare(self):
        import heapq
        # Weighted remaining distance follows the corridor around bends.
        self.field={}
        q=[(0.,p) for p in self.goals]
        heapq.heapify(q)
        while q:
            value,p=heapq.heappop(q)
            if p in self.field:continue
            self.field[p]=value
            x,y=p
            for dx,dy in ((-1,0),(0,1),(1,0),(0,-1),(-1,1),(1,-1),(1,1),(-1,-1)):
                n=x+dx,y+dy
                if n in self.field or n not in self.cost or not self.edge(p,n):continue
                if dx and dy and ((x+dx,y) not in self.cost or (x,y+dy) not in self.cost):continue
                step=(1.4142 if dx and dy else 1)*self.pitch*(1+self.width_weight/self.width[n]**2)
                heapq.heappush(q,(value+step,n))

    def potential(self,x,y):
        # Interpolate between cell centres to avoid a dead zone around half steps.
        p=self.cell(x,y)
        if p not in self.cost:return math.inf
        x=(x-self.x)/self.pitch
        y=(y-self.y)/self.pitch
        i,j=math.floor(x),math.floor(y)
        a,b=x-i,y-j
        fallback=self.field[p]+2
        return sum(w*self.field.get(q,fallback) for q,w in (
            ((i,j),(1-a)*(1-b)),((i+1,j),a*(1-b)),((i,j+1),(1-a)*b),((i+1,j+1),a*b)))

    def swept(self,f,u,v,near,far,margin):
        # A key can stop anywhere between near and far. Check the entire
        # tapered footprint against the local grid, including corner contacts.
        half=self.pitch*.5
        a,b=far*u,far*v
        xs=(0.,a+v*margin,a-v*margin,near*u+v*margin,near*u-v*margin)
        ys=(0.,b+u*margin,b-u*margin,near*v+u*margin,near*v-u*margin)
        x0,y0=self.cell(f.x+min(xs),f.y+min(ys))
        x1,y1=self.cell(f.x+max(xs),f.y+max(ys))
        pad=(abs(u)+abs(v))*half
        left=(abs(near*v+margin*u)+abs(near*u-margin*v))*half
        right=(abs(near*v-margin*u)+abs(near*u+margin*v))*half
        for i in range(x0,x1+1):
            x=self.x+i*self.pitch-f.x
            for j in range(y0,y1+1):
                if (i,j) in self.cost:continue
                y=self.y+j*self.pitch-f.y
                along=x*u+y*v
                across=y*u-x*v
                if along>far+pad or abs(across)>margin+pad:continue
                if near*across-margin*along>left or -near*across-margin*along>right:continue
                return False
        return True

    def slow(self,f,blocks):
        here=self.distance(f)
        if not 0<here<math.inf:return None
        if not hasattr(self,'field'):self.prepare()
        options=[]
        for i in (0,2,4,6):
            key=hs.KEYS[i]
            theta=math.radians(f.angle+45*i)
            u,v=math.cos(theta),math.sin(theta)
            def clear(d,slip):
                x=f.x+u*d-v*slip
                y=f.y+v*d+u*slip
                return self.segment(f,x,y) and (not blocks or not paths.obstructed(f,[ch.point(x,y)],blocks))
            for dt in (.07,.09,.12,.17,.23,.32,.44,.58,.74,.9,1.2,1.5):
                limit=dt*5+.30
                margin=.65
                if not clear(limit,0):break
                if not all(clear(limit,slip) for slip in (margin,-margin)):continue
                # Check undershoot along both sides of the stroke as well.
                if not all(clear(dt*3.,slip) for slip in (margin,-margin)):continue
                scores=[]
                for d in (dt*3.,dt*3.85+.09,dt*4.85+.15):
                    x=f.x+u*d
                    y=f.y+v*d
                    cell=self.cell(x,y)
                    if cell not in self.cost:break
                    inside=self.distance(ch.point(x,y))==0
                    scores.append(-1.2 if inside else self.potential(x,y)+.4/self.width[cell])
                if len(scores)!=3:break
                value=sum(scores)/3+.25*max(scores)-.3*dt
                options.append((value,key,dt,limit))
        for _,key,dt,limit in sorted(options):
            a=math.radians(f.angle+45*hs.KEYS.index(key))
            if self.swept(f,math.cos(a),math.sin(a),dt*3.,limit,margin):
                return key,dt,limit
        return None

    def select_course(self,f,blocks,budget):
        # Change the preference for room at a fork, never the footprint or step limit.
        for weight in (1.3,3.):
            if weight!=self.width_weight:
                self.width_weight=weight
                self.prepare()
            if all(self.trial(f,blocks,v,budget) is not None for v in (3.,3.85,4.8)):
                return True
        return False

    def trial(self,f,blocks,speed,budget=96):
        for i in range(budget+1):
            if self.distance(f)==0:return i
            if i==budget:break
            plan=self.slow(f,blocks)
            if not plan:break
            key,t,_=plan
            theta=math.radians(f.angle+45*hs.KEYS.index(key))
            d=speed*t+.09
            nxt=replace(f,x=f.x+d*math.cos(theta),y=f.y+d*math.sin(theta))
            if not self.segment(f,nxt.x,nxt.y) or paths.obstructed(f,[nxt],blocks):return None
            f=nxt
        return None

FILE='chest-ascent-v2.json'
DIGEST='715f18e8fdb264a317713c91bf23161cad0a5c48ab2e0e7edfa49a9eaa399e77'


@lru_cache(maxsize=2)
def _read(path,meta,digest,rev,source):
    if not path.is_file() or path.resolve()!=path or not 0<meta[0]<=262144:return {}
    with path.open('rb') as fp:raw=fp.read(262145)
    if hashlib.sha256(raw).hexdigest()!=digest:return {}
    data=json.loads(raw)
    if data['version']!=1 or data['rev']!=rev or data['source']!=source:return {}
    return data['entries']


def table():
    path=st.BASE/FILE
    try:
        s=path.stat()
        return _read(path,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),DIGEST,st.REV,moves._DIGEST)
    except (OSError,ValueError,TypeError,KeyError,RuntimeError):return {}


def entry(m):
    if not m.walkable or m.item!='chest_white' or m.access or m.unlock_marker is not False:return
    matches=[]
    for name,row in table().items():
        ident,key=name.split('/')
        if ident!=m.id:continue
        r=row['lift']
        if (dict(moves.index()).get(key)!=r or r['kind']!='ascent'
                or row['upper']['target']!=[m.x,m.y,m.z] or row['upper']['landing']!=r['target']
                or row['lower']['origin']!=r['source'][:2]):continue
        if row['lower']['npc']:
            data=npc_lanes.index()
            if data is None or not {pt[2] for pt in row['lower']['npc']}.issubset(set(data[1])):continue
        matches.append((key,row))
    if len(matches)==1:return matches[0]


def preview(at,ids,plan=None):
    import collection
    blocked=plan['blocked_reason'] if plan else ''
    if not plan:
        try:bridge.preflight()
        except Stop as exc:blocked=str(exc)
    done=st.progress()
    rows={}
    for ident in sorted({tag.split('/')[0] for tag in table()}):
        m=at.db.get(ident)
        if not m or (ids and m.id not in ids) or done.get(ident) in ch.FINAL:continue
        found=entry(m)
        if not found or collection.gate(at,m,done):continue
        if plan and (not collection.hold.permitted(at,m,plan.get('isolation')) or not collection.options(at,[m],done)):continue
        key,row=found
        cells=row['lower']['npc']
        rows[ident]=dict(setup=key,source=list(row['lift']['source']),landing=list(row['lift']['target']),
                         street_cells=len(cells),has_street=bool(cells),lanes=sorted({c[2] for c in cells}),verified=False)
    return dict(routes=rows,blocked_reason=blocked,inputs=0,verified=False)


def street_line(f,s,lower,blocks):
    """Trace a single street from the nearest observed lane to a broad entry."""
    data=npc_lanes.index()
    if data is None or not bridge.good(f):return []
    pts,keys,offsets,rings=data
    if pts is None:return []
    from gate_route import index as doors
    panels=[dict(x=r['points']['gate'][0],y=r['points']['gate'][1],radius=8) for r in doors().values()]
    occupied=blocks+panels
    nearby=npc_lanes._near(pts,offsets,f,5.)
    allowed={k for x,y,k in lower['npc']}
    if not nearby:return []
    levels=[float(pts[i,2]) for i in nearby.values()]
    if max(levels)-min(levels)>160:return []
    choices=[]
    for lane,start in nearby.items():
        if str(keys[lane]) not in allowed:continue
        lo,hi=map(int,offsets[lane:lane+2])
        for end in range(lo,hi):
            x,y,z=map(float,pts[end])
            q=s.cell(x,y)
            if s.width.get(q,0)<5 or abs(s.heights[q]/100-z)>104:continue
            for arc in npc_lanes._arcs(pts,start,end,lo,hi,rings[lane]):
                if np.ptp(arc[:,2])>160 or np.max(np.abs(np.diff(arc[:,2])))>45:continue
                dist=np.linalg.norm(np.diff(arc[:,:2],axis=0),axis=1)
                if dist.max()>4.01:continue
                total=float(dist.sum())
                if total>260 or total>1.3*math.hypot(f.x-x,f.y-y)+6:continue
                join=math.hypot(f.x-arc[0,0],f.y-arc[0,1])
                choices.append((total+float(join)*4+s.cost[q]*s.pitch*.85-s.width[q],arc))
    # Keep each shortcut close to the curve. A blocked join is never jumped.
    for _,arc in sorted(choices,key=lambda t:t[0])[:12]:
        pts2=[ch.point(float(x),float(y)) for x,y,z in arc]
        if paths.obstructed(f,pts2,occupied):continue
        line=[]
        a=f
        i=0
        while i<len(pts2):
            for j in range(min(i+11,len(pts2)-1),i-1,-1):
                b=pts2[j]
                if a.distance(b)>19 or paths.obstructed(a,[b],occupied):continue
                if any(paths.distance_to_line(dict(x=p.x,y=p.y),a,b)>1.65 for p in pts2[i:j]):continue
                break
            else:break
            line.append(b)
            a=b
            i=j+1
        if i==len(pts2):return line
    return []


def approach(f,m,row,blocks):
    """Prefer a roomy street cell on the same component as the prompt."""
    s=Footway(row['lower'])
    if s.safe(f.x,f.y):return []
    via=street_line(f,s,row['lower'],blocks)
    if via:return via
    candidates=[]
    for x,y,lane in row['lower']['npc']:
        if (x,y) not in s.cost:continue
        point=ch.point(s.x+x*s.pitch,s.y+y*s.pitch)
        if paths.obstructed(point,[point],blocks):continue
        if s.width[x,y]<5:continue
        score=point.distance(f)+s.cost[x,y]*s.pitch*.85-s.width[x,y]
        candidates.append((-score,s.width[x,y],x,y,point))
    for *_,point in sorted(candidates,reverse=True)[:5]:
        line=paths.plan(f,point,blocks)
        if line and line[-1]==point and not paths.obstructed(f,line,blocks):return line
    raise ch.Blocked('没有从街道接近升跃入口的连续路线')


def guard(at,m,d):
    ensure(d.get('lifts') is True,'未启用升跃装置')
    bridge.guard(at,m,d,ascent=True)


MAX_STEPS=96


def entrance(row):
    s=Footway(row['lower'])
    s.trigger=row['lift']['trigger']
    s.z=row['lift']['source'][2]
    return s


def prepare_upper(row,angle,blocks):
    s=Footway(row['upper'])
    p=hs.Fix(*row['upper']['landing'][:2],angle,1.36,20,.3)
    if s.width.get(s.cell(p.x,p.y),0)*s.pitch>3.25 and bridge.can_finish(s,row['upper'],angle,blocks):
        return s,False
    ensure(not any(p.distance(ch.point(b['x'],b['y']))<b.get('radius',11) for b in blocks)
           and all(s.trial(p,blocks,speed,16) is not None for speed in (3.,3.85,4.8)),
           '升跃后走位余量不足')
    s.fine=False
    return s,True


def observed(c,at,m,d,surface,f,*,upper=False):
    # Slow travel below is one continuous observation. Above, reacquire normal
    # landmarks and persist a fresh resume point after every measured step.
    visible=cam.observer()
    with c.scene_interval():
        c.world()
        try:
            c.button('R',True)
            c.hold(.75)
            start=cam.locate(c,visible,f)
            ensure(bridge.good(start) and start.distance(f)<.8 and surface.segment(f,start.x,start.y),
                   '观察模式起点不一致')
            if not upper and (start.distance(f)>.3 or bridge.delta(f.angle,start.angle)>1):
                ensure(surface.select_course(start,paths.failed(),MAX_STEPS-d['lift_steps']),
                       '观察姿态改变后未找到可走路线')
            f=start
            recent=[f]
            for _ in range(1 if upper else MAX_STEPS-d['lift_steps']):
                if surface.distance(f)==0:break
                guard(at,m,d)
                blocks=paths.failed()
                plan=surface.slow(f,blocks)
                ensure(plan,'升跃附近无法安全落脚')
                key,duration,limit=plan
                angle=math.radians(f.angle+45*hs.KEYS.index(key))
                end=ch.point(f.x+limit*math.cos(angle),f.y+limit*math.sin(angle))
                from gate_route import near_panel
                ensure(not near_panel(f,end) and visible(c.grab()),'附近有门栏或观察状态变化')
                if not upper:
                    d['lift_steps']+=1
                    ch.checkpoint(d)
                c._move(key,duration,visible,.10)
                c.hold(.31)
                nxt=cam.locate(c,visible,f)
                ensure(bridge.good(nxt) and nxt.distance(f)<=limit+.25,'观察慢行超出预计范围')
                bridge.checked_step(surface,f,(nxt,),key,limit)
                ensure(not paths.obstructed(f,[nxt],blocks),'偏入已知受阻路段')
                d['steps']=d.get('steps',0)+1
                d.update(last=[nxt.x,nxt.y])
                if not upper:ch.checkpoint(d)
                f=nxt
                if len(recent)>=4 and surface.distance(f)>0:
                    ensure(max(q.distance(f) for q in recent[-4:])>.55 and
                           sum(q.distance(f)<.18 for q in recent[-8:])<2,'慢行停滞或反复折返')
                recent.append(f)
        finally:c.button('R',False)
    c.hold(.72)
    now=ch.position(c,f,walk_only=True)
    ensure(bridge.good(now) and now.distance(f)<.9 and surface.segment(f,now.x,now.y),
           '退出观察后未核实当前位置')
    return now


def approach_pad(c,at,m,d,row,f):
    surface=entrance(row)
    ensure(bridge.good(f) and surface.safe(f.x,f.y),'尚未进入升跃入口的连续地面')
    if surface.distance(f)==0:return f
    if d.get('lift_target')!=m.id:d.update(lift_target=m.id,lift_steps=0)
    remaining=MAX_STEPS-d['lift_steps']
    blocks=paths.failed()
    ensure(0<remaining<=MAX_STEPS and surface.select_course(f,blocks,remaining),
           '通向升跃装置的慢行余量不足')
    if surface.width_weight>1.3:c.log('升跃入口窄路余量不足，改用留出更多侧向空间的走法')
    now=observed(c,at,m,d,surface,f)
    ensure(surface.distance(now)==0,'升跃入口未核实，未交互')
    return now


def finish(c,at,m,d,s,f,frame):
    state=d['hook_leg']
    if not state.get('slow'):return bridge.walk(c,at,m,d,s,f,frame)
    while s.distance(f)!=0:
        guard(at,m,d)
        ensure(state['steps']<16 and len(state['stalled'])<2 and bridge.good(f)
               and s.safe(f.x,f.y) and bridge.unopposed(frame),'升跃落地后观察条件变化')
        ensure(field_runner.profile().is_file() and not field_runner.ready(c),'跑图角色变化')
        now=observed(c,at,m,d,s,f,upper=True)
        _,frame,g,h=bridge.pair(c)
        ensure(all(now.distance(q)<.7 and s.segment(now,q.x,q.y) for q in (g,h)),
               '升跃后重新定位失败')
        state['steps']+=1
        state['stalled']=state['stalled']+[True] if h.distance(f)<.18 else []
        bridge.stage(c,m,d,s,h,frame)
        f=h
    return bridge.walk(c,at,m,d,s,f,frame)


def clear(a):
    if not exploring(a) or ch.icon_rows(a):return False
    p=Page(words(a,(18,292,1598,833),1.1))
    p.guard()
    return not p.any('交谈','翻找','领取','支付','购买','确认','调查','重启','开箱','开启宝箱',
                     '传送','拾取','对话','放下','投掷','钩索','消耗','兑换','解锁','商店')


def on_pad(at,m,d,c,row,f,ref):
    lower=entrance(row)
    lift=row['lift']
    source=ch.point(*lift['source'][:2])
    a,b,g,h=bridge.pair(c)
    for p in (g,h):
        ensure(p.distance(f)<.8 and lower.distance(p)==0 and p.distance(source)<lift['trigger']-.2,
               '未核实升跃装置触发范围')
    one=grid_lift.label(a,ref,2.)
    two=grid_lift.label(b,ref,2.6)
    ensure(one and two and math.dist(one,two)<=3 and clear(a) and clear(b),'没有唯一升跃装置提示')
    guard(at,m,d)
    frame=c.grab()
    now=bridge.locator().fix(frame)
    ensure(bridge.good(now) and now.distance(h)<.7 and lower.distance(now)==0
           and now.distance(source)<lift['trigger']-.2 and bridge.delta(now.angle,h.angle)<2
           and not np.array_equal(frame[:950],b[:950]) and exploring(frame)
           and grid_lift.lift_key(frame,ref)==two and same_spot(b,frame,(two[0]+54,two[1]),38,15),
           '按键前升跃提示或位置变化')
    return frame,now


def landing(s,row,ref,start,before,a,b,g,h):
    point=ch.point(*row['lift']['target'][:2])
    for frame,position in ((a,g),(b,h)):
        ensure(bridge.good(position) and position.distance(point)<2.4 and position.distance(start)>6
               and bridge.delta(start.angle,position.angle)<8 and s.safe(position.x,position.y)
               and exploring(frame) and not grid_lift.lift_key(frame,ref),'升跃落点或装置提示未核实')
    old,first,second=map(describe,(before,a,b))
    ensure(old is not None and same_view(first,second) and not same_view(old,first) and not same_view(old,second),
           '升跃前后地标没有稳定变化')


def run(c,at,m,d,f,route):
    key,row=route
    guard(at,m,d)
    ensure(not d.get('hook_leg') and not d.get('hook_watch') and row['lower']['npc'],'缺少独立的升跃入口')
    ref=grid_lift.reference()
    ensure(field_runner.profile().is_file() and not field_runner.ready(c),'跑图角色变化')
    line=approach(f,m,row,paths.failed())
    if line:
        try:f=ch.follow(c,m,f,d,line,precise=True,street_surface=Footway(row['lower']))
        except ch.Collision as exc:raise ch.Blocked('升跃街道入口受阻') from exc
    prepare_upper(row,f.angle,paths.failed())
    f=approach_pad(c,at,m,d,row,f)
    ensure(not field_runner.ready(c),'升跃前角色变化')
    upper,slow=prepare_upper(row,f.angle,paths.failed())
    before,p=on_pad(at,m,d,c,row,f,ref)
    guard(at,m,d)
    ensure(entry(m)==route,'升跃入口数据发生变化')
    for other,r in moves.index():
        if other!=key and r['kind']=='ascent':
            ensure(math.dist((p.x,p.y),r['source'][:2])>r['trigger']+.8,'有多个升跃装置在附近')
    d['hook_leg']=dict(kind='ascent',setup=key,source=d['ticket'],stage='issued',target=m.id,
                       digest=DIGEST,slow=slow,start=[p.x,p.y],steps=0,stalled=[])
    ch.checkpoint(d)
    bridge.guard(at,m,d,issuing=True,ascent=True)
    c.tap('F',.105)
    c.hold(3.84)
    a,b,g,h=bridge.pair(c)
    landing(upper,row,ref,p,before,a,b,g,h)
    bridge.stage(c,m,d,upper,h,b)
    return finish(c,at,m,d,upper,h,b)


def upper_map(m,state):
    found=entry(m)
    ensure(found and found[0]==state.get('setup') and state.get('kind')=='ascent' and
           state.get('digest')==DIGEST and state.get('target')==m.id,'升跃落点数据变化')
    return Footway(found[1]['upper'])
