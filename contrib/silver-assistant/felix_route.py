"""Local, revision-scoped route to the upper corridor. No dial or chest input."""
import math,json,time
import atlas_store as store
from client import Stop,np
from growth import ensure
from vision import Page,words,same_spot,exploring
import chest_run as ch
from chest_run import point,position,step_over
from field_runner import ready
import field_camera as cam
import prism_task as prism
from loft_task import adjusted

ID='SP3259'
GUIDE=(3668,1024)
LAND=(3665,1069)
ENTRY=(3687,1084)
REGION=(420,30,1510,368)
UNRESOLVED={'登台待核验','翻窗待核验','出窗待核验','返回街道待核验'}

def calibrated():
    return all((store.WORLD/name).is_file() for name in ('观察姿态.npz','光釜标定.npz','跑图角色.npz'))

def file():return store.WORLD/'走廊入口.json'
def state():
    if not file().is_file():return {}
    d=json.loads(file().read_text('utf8'))
    ensure(type(d)==dict and d.get('target')==ID and d.get('stage'),'走廊入口记录异常')
    return d

def stamp(ticket,stage,f):
    store.write_json(file(),dict(ticket=ticket,stage=stage,target=ID,xy=[f.x,f.y],at=time.time()))

def street(q):return 3629<q.x<3709 and 987<q.y<1059
def roof(q):return 3656<q.x<3691 and 1060<q.y<1095
def room(q):return 3691<q.x<3722 and 1055<q.y<1094

def locate(c,where):
    f=position(c,walk_only=True)
    ensure(where(f),'当前位置偏离走廊路线')
    return f

def navigate(c,points,where,*,tol=3.25,allow=None):
    f=locate(c,where)
    for x,y in points:
        q=point(x,y)
        misses=0
        for _ in range(8):
            d=f.distance(q)
            if d<=tol:break
            ensure(d<=23 and misses<3,'走廊入口受阻或偏离')
            if ready(c):
                f=locate(c,where)
                continue
            if allow:allow()
            k=adjusted(f,q,misses)
            c.walk(k,max(.085,min(.55,(d-1.8)/15)))
            c.hold(.48)
            now=position(c,f,walk_only=True)
            ensure(where(now) and now.distance(f)<17,'走廊下一段定位偏离')
            c.log(f'走廊 {x},{y} {k} 到 {now.x},{now.y}')
            misses=misses+1 if now.distance(q)>d-.5 else 0
            f=now
        else:raise Stop('走廊转角未通过')
    return f

def profile():
    ref=prism.profile()
    key=store.WORLD/'走廊钩索.npz'
    if key.is_file():
        with np.load(key,allow_pickle=False) as src:t=src['key']
        ensure(t.shape==(19,15,3) and t.dtype==np.uint8 and t.std()>10,'走廊按键校准不正确')
        ref['additional_key']=t
    return ref

def hook(a,ref):
    if not exploring(a):return None
    found=prism.hook_at(a,ref,region=REGION)
    if found and 641<=found[0]<=1140 and 48<=found[1]<=216:return found

def latch(c,ref,ticket):
    ready(c)
    c.hold(.83)
    spot=None
    for _ in range(2):
        f=locate(c,street)
        ensure(f.distance(point(3667,1042))<4.2 and abs(cam.error(-178,f.angle))<5,'钩索站位不匹配')
        a=c.grab()
        new=hook(a,ref)
        ensure(new and (spot is None or math.dist(new,spot)<3),'走廊钩索不唯一或已改变')
        x,y=spot=new
        ensure(prism.hook_text(a,x,y),'未复核钩索文字')
        q=Page(words(a,(710,277,1553,892),1.45))
        q.guard()
        ensure(not q.items,'有其他交互或文字遮挡')
        c.hold(.16)
    ensure(state().get('stage') not in UNRESOLVED,'上次转场尚未核实')
    stamp(ticket,'登台待核验',f)
    b=c.grab()
    ensure(hook(b,ref)==spot and same_spot(a,b,(x+34,y+14),33,14),'钩索已变化')
    c.tap('F',.135)
    c.hold(4.1)
    h=locate(c,roof)
    ensure(h.distance(point(*LAND))<5 and h.distance(f)>18 and not hook(c.grab(),ref),'未核实登台落点')
    j=locate(c,roof)
    ensure(j.distance(h)<2 and abs(cam.error(-178,j.angle))<6,'登台后定位不稳')
    stamp(ticket,'已到露台',j)
    return j

def climb(c,ticket):
    ensure(state().get('stage') not in UNRESOLVED,'上次转场尚未核实')
    ready(c)
    ref=profile()
    f=locate(c,street)
    ensure(f.distance(point(*GUIDE))<31,'未到达街道')
    if not hook(c.grab(),ref):
        f=cam.turn(c,point(*GUIDE),-178,street,tol=3.5,limit=12)
        f=cam.drift(c,f,point(3668,1026),street,tol=2.6,limit=7)
    for _ in range(7):
        if hook(c.grab(),ref):return latch(c,ref,ticket)
        ensure(3663<f.x<3674 and 1018<f.y<1044 and abs(cam.error(-178,f.angle))<5,'未对正街道钩索')
        c.walk('W',max(.085,min(.34,(1044-f.y)/16)))
        c.hold(.85)
        g=locate(c,street)
        ensure(g.y>f.y+.7 and g.distance(f)<10,'靠近钩索时受阻')
        f=g
    raise Stop('未找到走廊钩索，停止接近')

def cross(c,ticket):
    current=state()
    ensure(current.get('ticket')==ticket and current.get('stage')=='已到露台'
           and 0<=time.time()-current.get('at',0)<145,'缺少本轮登台证据')
    f=locate(c,roof)
    ensure(f.distance(point(*LAND))<=5 and abs(cam.error(-178,f.angle))<6,'不在登台落点')
    f=navigate(c,[(3675,1073),(3681,1074),(3682,1083),(3687,1082)],roof,tol=3.05)
    for _ in range(5):
        if 3685.6<=f.x<=3689.3 and 1083.1<=f.y<=1086.7:break
        q=point(3688,1084.7)
        ensure(f.distance(q)<9,'未对准走廊入口')
        f=cam.drift(c,f,q,roof,tol=.8,limit=3)
    ensure(3685.6<=f.x<=3689.3 and 1083.1<=f.y<=1086.7 and abs(cam.error(168,f.angle))<15,'未到窗前')
    ready(c)
    g=locate(c,roof)
    ensure(f.distance(g)<1.5 and 1083.1<=g.y<=1086.7 and g.direction(point(3699,1083))=='A','窗口方向变化')
    ensure(state()==current,'登台记录变化')
    stamp(ticket,'翻窗待核验',g)
    step_over(c,'A')
    c.hold(1.12)
    h=locate(c,room)
    ensure(h.x-g.x>7 and h.distance(point(3699,1083))<6,'未确认穿过窗口')
    j=locate(c,room)
    ensure(j.distance(h)<2,'入窗后位置不稳定')
    stamp(ticket,'已到窗口内侧',j)
    return j

def corridor(c,allow):
    f=locate(c,room)
    if f.x<3703:
        ensure(f.y>1079,'不在走廊入口房间')
        if f.x>3698 and f.y<1085:
            f=navigate(c,[(3695,1083)],room,tol=2.4,allow=allow)
        if f.y<1085:
            allow()
            c.walk(f.direction(point(f.x,1090)),.46)
            c.hold(.56)
            f=locate(c,room)
        ensure(1084.8<f.y<1091,'未避开门边的桌椅')
        f=navigate(c,[(3706,1086)],room,tol=2.9,allow=allow)
        ensure(f.x>3702,'未穿过门洞')
    if f.y>1080:
        f=navigate(c,[(3710,1078)],room,tol=3.3,allow=allow)
    if f.y>1072:
        f=navigate(c,[(3708,1068)],room,tol=3.4,allow=allow)
    ensure(f.distance(point(3712,1064.5))<10,'未进入保险箱附近')
    allow()
    if f.distance(point(3712,1065))>4.9:
        f=navigate(c,[(3712,1065)],room,tol=4.9,allow=allow)
    allow()
    return f

def approach(c,m,ticket):
    from safe_task import tracked
    from dataclasses import replace
    ensure(m.id==ID and m.item=='chest_safe' and m.dist(3712,1064.5)<1,'不是已标定的走廊锁箱')
    def valid():
        ensure(store.progress().get(ID) not in ch.FINAL,'已处理或仍待核验')
    def inside():
        valid()
        ensure(tracked(c.grab()),'室内目标提示不完整')
    valid()
    s=state()
    ensure(s.get('stage') not in UNRESOLVED,'上次转场未核实')
    f=position(c,walk_only=True)
    if room(f) and tracked(c.grab()):
        inside()
    else:
        if not (s.get('ticket')==ticket and s.get('stage')=='已到露台' and roof(f)):
            ensure(not tracked(c.grab()),'正在追踪其他锁箱')
            ensure(calibrated(),'缺少本机街道标定，无法自动登台')
            profile()
            cam.observer()
            street_start=replace(m,x=GUIDE[0],y=GUIDE[1])
            if not street(f) or f.distance(street_start)>=30:
                ensure(f.distance(street_start)<720,'超出走廊街道寻路范围')
                d=dict(ticket=ticket,mode='puzzle',target=ID,phase='前往钩索',steps=0)
                try:f=ch.travel(c,street_start,f,d)
                except ch.Blocked as exc:raise ch.PuzzleBlocked(str(exc)) from exc
            valid()
            climb(c,ticket)
        valid()
        cross(c,ticket)
        inside()
        c.hold(.23)
        inside()
    h=corridor(c,inside)
    stamp(ticket,'已到走廊',h)
    return h

def back_to_window(c):
    f=locate(c,room)
    ensure(f.distance(point(3712,1065))<12,'不在走廊锁箱旁')
    f=navigate(c,[(3707,1078),(3706,1086),(3695,1086)],room,tol=3.55)
    for _ in range(4):
        if f.x<3696 and 1085<=f.y<=1087.7:break
        q=point(3693.4,1086.4)
        ensure(f.distance(q)<9,'返程窗口偏移')
        f=cam.drift(c,f,q,room,tol=1.,limit=3)
    ensure(3691<f.x<3696 and 1085<=f.y<=1087.7,'未到返程窗口')
    return f

def exit_window(c,ticket,f):
    g=locate(c,room)
    ensure(g.distance(f)<1.5 and 3691<g.x<3696 and 1085<=g.y<=1087.7,'返程站位变化')
    stamp(ticket,'出窗待核验',g)
    step_over(c,g.direction(point(3681,1085)))
    c.hold(.7)
    g=locate(c,roof)
    ensure(g.distance(point(3682,1085))<6,'未确认回到露台')
    stamp(ticket,'已回露台',g)
    return g

def descend(c,ticket):
    f=navigate(c,[(3674,1085),(3665,1084),LAND],roof,tol=3.15)
    ensure(f.distance(point(*LAND))<3.3,'未到露台缺口')
    stamp(ticket,'返回街道待核验',f)
    c.walk(f.direction(point(3665,1046)),1.23)
    c.hold(1.32)
    h=locate(c,street)
    ensure(3656<h.x<3677 and 1035<h.y<1059,'回到街道时定位异常')
    f=navigate(c,[(3666,1040),GUIDE],street,tol=4.7)
    stamp(ticket,'已回街道',f)
    return f

def leave(c,ticket):
    s=state()
    ensure(s.get('ticket')==ticket and store.progress().get(ID)=='已确认','返程没有同一锁箱记录')
    if s.get('stage')=='已回街道':
        f=locate(c,street)
        ensure(f.distance(point(*GUIDE))<7,'返程站位变化')
        return f
    if s.get('stage')=='已到走廊':
        f=back_to_window(c)
        exit_window(c,ticket,f)
    else:ensure(s.get('stage')=='已回露台','返程阶段不明')
    return descend(c,ticket)
