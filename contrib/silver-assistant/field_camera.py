"""Local yaw control using free movement and observation-mode strafing."""
import math
from client import cv2,np,Stop
from vision import exploring
from atlas_store import WORLD
from growth import ensure
import chest_run as ch
from ash_flow import locator
from field_runner import ready

def error(target,angle):return (target-angle+180)%360-180

def edges(img):return cv2.Laplacian(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),cv2.CV_32F)

def match(img,template):
    return float(cv2.matchTemplate(edges(img),edges(template),cv2.TM_CCOEFF_NORMED)[0,0])

def observer():
    path=WORLD/'观察姿态.npz'
    ensure(path.is_file(),'缺少观察姿态标定')
    with np.load(path,allow_pickle=False) as src:ref=src['eye']
    ensure(ref.shape==(49,48,3) and ref.dtype==np.uint8 and ref.std()>10,'观察标定异常')
    def visible(img):
        return not exploring(img) and match(img[15:64,937:985],ref)>.70
    return visible

def locate(c,visible,old):
    one=None
    for _ in range(5):
        a=c.grab()
        ensure(visible(a),'未确认观察界面，暂停校正')
        try:f=locator().solve(a[50:235,98:283])
        except Stop:continue
        ensure(f.distance(old)<21 and abs(error(f.angle,old.angle))<4,'观察模式中定位或朝向变化')
        if one and f.distance(one)<2 and abs(error(f.angle,one.angle))<2:return f
        one=f
    raise Stop('未获得稳定的观察定位')

def drift(c,f,q,allowed,*,tol=3.5,limit=6):
    if f.distance(q)<tol:return f
    visible=observer()
    ensure(allowed(f) and allowed(q) and f.distance(q)<48,'超出局部校正区域')
    from contextlib import nullcontext
    window=getattr(type(c),'scene_interval',None)
    with window(c) if window else nullcontext():
        c.world()
        try:
            c.button('R',True)
            c.hold(.75)
            old=f
            f=locate(c,visible,old)
            ensure(f.distance(old)<3 and allowed(f),'观察前位置变化')
            for _ in range(limit):
                d=f.distance(q)
                if d<tol:break
                ensure(allowed(f),'偏离操作区域')
                key=f.direction(q)
                c._move(key,min(3.45,max(.12,(d-.95)/3.85)),visible,.128)
                c.hold(.31)
                now=locate(c,visible,f)
                c.log(f'观察横移 {key} {now.x},{now.y} 角度 {now.angle}')
                f=now
                if f.distance(q)>d-.72:break
        finally:
            c.button('R',False)
    c.hold(.72)
    now=ch.position(c,f,walk_only=True)
    ensure(allowed(now) and now.distance(f)<4,'退出观察后位置变化')
    return now

def anchor(mid,angle,dist):
    a=math.radians(angle)
    return ch.point(mid.x+dist*math.cos(a),mid.y+dist*math.sin(a))

def turn(c,mid,target,allowed,*,tol=6,limit=12):
    c.begin()
    f=ch.position(c,walk_only=True)
    ensure(allowed(f) and f.distance(mid)<32,'不在转向区域')
    ready(c)
    slow=0
    for _ in range(limit):
        f=ch.position(c,f,walk_only=True)
        delta=error(target,f.angle)
        if abs(delta)<=tol:return f
        sign=1 if delta>0 else -1
        offset=min(12,abs(delta)*.55)
        q=anchor(mid,f.angle,-sign*offset)
        f=drift(c,f,q,allowed,limit=4)
        ensure(f.distance(q)<18,'横移受阻，未执行大幅转向')
        delta=error(target,f.angle)
        if abs(delta)<=tol:return f
        k='D' if delta>0 else 'A'
        max_dist=24
        while max_dist>=6 and not allowed(anchor(f,f.angle,sign*(max_dist+4))):max_dist-=3
        ensure(max_dist>=6,'已抵达转向边界')
        c.walk(k,min(max_dist/12,max(.13,(abs(delta)-1.5)/10)))
        c.hold(.59)
        new=ch.position(c,f,walk_only=True)
        ensure(allowed(new) and f.distance(new)<32,'离开局部转向范围')
        c.log(f'转向 {k} {f.angle} → {new.angle} 位置 {new.x},{new.y}')
        left=abs(error(target,new.angle))
        if left<=tol:return new
        slow=slow+1 if left>abs(delta)-2 else 0
        ensure(slow<2,'视角没有收敛，停止转向')
        f=new
    raise Stop('达到转向上限')
