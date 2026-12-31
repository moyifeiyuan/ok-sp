"""Local recognition of a socket, barrier and chest. No input or progress writes."""
import math
from client import Stop,np,cv2
import chest_run as ch
import chest_hook as bridge
import grid_chain
import grid_grip
from growth import ensure
from vision import Page,words,exploring


def prompt(a,scale):
    return ch.key_prompt(a[410:742,895:1470],('开启宝箱','打开宝箱','开启精工宝箱','打开精工宝箱'),scale)


def socket(a,side):
    if side not in (-1,1):return
    h,s,v=cv2.split(cv2.cvtColor(a[:900],cv2.COLOR_BGR2HSV))
    gold=(h>=17)&(h<=34)&(s>75)&(v>193)
    specular=(s<71)&(v>140)
    icons=cv2.dilate(gold[170:805,400:1700].astype(np.uint8),np.ones((6,6),np.uint8))
    hits=[]
    for left,top,w,height,n in cv2.connectedComponentsWithStats(icons)[2][1:].tolist():
        if not (45<=w<=128 and 44<=height<=120 and .65<=w/height<=1.65 and n>1600):continue
        x=400+left+w//2
        y=170+top+height//2
        if not 440<=y<=730 or not 535<=x<=1450:continue
        if min(specular[y-85:y+85,x-127:x-69].mean(),specular[y-85:y+85,x+67:x+125].mean())<.075:continue
        def box(channel,l,r,up,down):
            left,right=(x+l,x+r) if side==1 else (x-r,x-l)
            return channel[max(0,y+up):y+down,max(0,left):max(0,right)]
        wire=box(gold,130,280,55,165)
        linked=int(wire.sum())>=95 and int(wire.any(axis=0).sum())>=36
        a1,a2,a3=(box(t,214,815,-400,130) for t in (h,s,v))
        if a1.size<160000:continue
        blue=float(((a1>=99)&(a1<=119)&(a2>95)&(a3>148)).mean())
        red=float((((a1<=6)|(a1>=158))&(a2>115)&(a3>185)).mean())
        sparkle=int(((a1>82)&(a1<101)&(a2>45)&(a3>179)).sum())
        hits.append(dict(center=[x,y],wire=linked,barrier=blue>.018 and red>.0015,
                         clear=blue<.002 and red<.0003 and sparkle>240 and linked))
    if len(hits)==1:return hits[0]


def inspect(a,b,f,g,points,box,*,archive=False):
    ensure(all(isinstance(t,np.ndarray) and t.dtype==np.uint8 and
               (t.shape==(1080,1920,3) or archive and t.shape==(1000,1920,3)) for t in (a,b))
           and a.shape==b.shape and not np.array_equal(a[:950],b[:950]),'画面未刷新或尺寸异常')
    ensure(bridge.good(f) and bridge.good(g) and f.distance(g)<.85
           and bridge.delta(f.angle,g.angle)<2,'未获得稳定的电网定位')
    seat=points['seated']
    gap=math.hypot(g.x-seat[0],g.y-seat[1])
    if gap>18 and g.distance(box)>12:return 'outside'
    if not archive and not all(exploring(t) for t in (a,b)):return 'unknown_interface'
    if any(ch.grid_departure(t) for t in (a,b)):return 'leaving'
    screens=[Page(words(t,(8,372,553,589),1.55)) for t in (a,b)]
    for screen in screens:screen.guard()
    active=[p.any('关闭故障电网','使用液银操控','电激核心','按下重置') or
            any('电网' in w.s or '电激' in w.s for w in p.items) for p in screens]
    if active[0]!=active[1]:return 'transition'
    if not any(active) and max(g.distance(box),f.distance(box))<5:
        hits=[prompt(t,z) for t,z in ((a,1.6),(b,2.3))]
        if (all(hits) and hits[0][0]==hits[1][0] and math.dist(hits[0][1],hits[1][1])<=4
                and not any(ch.icon_rows(t) for t in (a,b))):
            for t in (a,b):
                q=Page(words(t,(655,300,1590,857),1.1))
                q.guard()
                if q.any('是否','消耗','领取','支付','钥匙','购买','交谈','兑换','放下','投掷','解锁'):return 'conflict'
            return 'open_prompt'
    if not 3<=gap<=14:return 'unresolved'
    phi=math.radians(g.angle)
    screen=(box.x-seat[0])*math.cos(phi)+(box.y-seat[1])*math.sin(phi)
    facing=((seat[0]-g.x)*math.sin(phi)-(seat[1]-g.y)*math.cos(phi))/gap
    if abs(screen)<3 or facing<.72:return 'wrong_angle'
    one,two=(socket(t,1 if screen>0 else -1) for t in (a,b))
    if not one or not two or math.dist(one['center'],two['center'])>40:return 'unresolved'
    if all(active) and one['barrier'] and two['barrier']:
        distances=[grid_grip.meters(t) for t in (a,b)]
        if distances[0] is not None and distances[0]==distances[1] and distances[0]<=10:return 'barrier_active'
    if not any(active) and one['clear'] and two['clear']:return 'shield_absent'
    return 'transition'


def view(at,m,cancel,notify):
    from bg_capture import Reader
    pair=grid_chain.binding(at,m)
    ensure(pair,'电网与箱子关联不明确')
    box,layout,record=pair
    with Reader(cancel,notify or (lambda *a:None),timeout=45) as reader:
        a=reader.grab()
        reader.sleep(.24)
        b=reader.grab()
        f,g=grid_grip.fix(a),grid_grip.fix(b)
        status=inspect(a,b,f,g,layout['points'],box)
        reader.check()
    ensure(grid_chain.binding(at,m)==pair,'地图关联已变化')
    return dict(grid=m.id,chest=box.id,signal=status,read_only=True,inputs=0,
                solved=False,collected=False,verified=False)
