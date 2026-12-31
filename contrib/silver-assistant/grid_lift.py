"""Read the springboard prompt and double-check the active grid objective."""
import math
from client import Stop,cv2,np
import atlas_store as st
import chest_run as ch
from growth import ensure
from vision import exploring,words,Page,same_spot

TARGET='SP2283'
LIFT=(4993.8,615.2)


def reference():
    path=st.WORLD/'升跃按键.npz'
    ensure(path.is_file() and path.resolve()==path and path.stat().st_size<12000,'没有本机升跃装置按键标定')
    with np.load(path,allow_pickle=False) as data:key=data['key']
    ensure(key.shape==(23,24,3) and key.dtype==np.uint8 and key.std()>15,'升跃装置按键标定无效')
    return key


def lift_key(a,ref):
    roi=a[284:780,340:1520]
    resp=cv2.matchTemplate(roi,ref,cv2.TM_CCOEFF_NORMED)
    # The floating prompt can be rasterized between screen pixels. Compare
    # the four half-pixel phases across the whole ROI, including competitors.
    for dx,dy in ((.5,0),(0,.5),(.5,.5)):
        phase=cv2.warpAffine(ref,np.float32([[1,0,dx],[0,1,dy]]),(24,23),
                             flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        np.maximum(resp,cv2.matchTemplate(roi,phase,cv2.TM_CCOEFF_NORMED),out=resp)
    _,v,_,(x,y)=cv2.minMaxLoc(resp)
    if v<.88:return
    resp[max(y-9,0):y+10,max(x-9,0):x+10]=0
    if resp.max()>.83:return
    return x+352,y+295


def objective(a):
    # Re-read a missed title or a weak meter label on the same frame.
    first=Page(words(a,(8,372,553,589),1.55))
    value=ch.grid_distance(first)
    if value is not None:return value
    prior=[w.s for w in first.items if 82<=w.x<=175 and 506<=w.y<=537]
    if len(prior)>1:return
    second=Page(words(a,(8,372,553,589),1.8))
    value=ch.grid_distance(second)
    if value is not None and (not prior or prior==[f'{value}m']):return value


def label(a,ref,scale):
    if not exploring(a) or ch.grid_departure(a):return
    key=lift_key(a,ref)
    if key is None:return
    x,y=key
    p=Page(words(a,(x+13,y-32,x+132,y+34),scale))
    p.guard()
    if len(p.items)!=1 or not p.find('升跃装置',region=(x+44,y-7,x+62,y+7),minimum=.7):return
    return key


def read(a,ref,scale):
    key=label(a,ref,scale)
    if key is None:return
    x,y=key
    meters=objective(a)
    if meters is None or not 7<=meters<=16:return
    return (x,y),meters


def confirm(c,f,ref):
    ensure(f.distance(ch.point(*LIFT))<6 and f.count>=14 and f.error<.83,'没有核实升跃装置位置')
    prev=None
    for scale in (2.,2.6):
        a=c.grab()
        hit=read(a,ref,scale)
        ensure(hit is not None,'未确认升跃装置、按键及电网任务')
        key,distance=hit
        if prev:
            ensure(not np.array_equal(last[:950],a[:950]) and prev[1]==distance and math.dist(prev[0],key)<=4,
                   '升跃装置位置或任务变化')
        prev,last=hit,a
        c.hold(.14)
    scene=Page(words(a,(18,292,1598,833),1.1))
    scene.guard()
    ensure(not scene.any('交谈','翻找','领取','支付','购买','确认','调查','重启','开箱','开启宝箱','传送','拾取','对话','放下','投掷'),'周围还有其他交互')
    b=c.grab()
    ensure(exploring(b) and lift_key(b,ref)==key and same_spot(a,b,(key[0]+54,key[1]),38,15),
           '升跃前画面变化')
    from ash_flow import locator
    now=locator().solve(b[50:235,98:283])
    ensure(valid_fix(now) and now.distance(f)<1.8 and now.distance(ch.point(*LIFT))<6,
           '升跃前定位变化')
    return prev


def departure(frame):
    if not exploring(frame):return False
    return ch.grid_departure(frame)


def valid_fix(f):
    return f.count>=14 and 0<=f.error<.83 and 1.30<f.scale<1.44


def landed(start,frames,fixes):
    top=ch.point(5004.35,614.36)
    if len(frames)!=2 or len(fixes)!=2 or np.array_equal(frames[0][:950],frames[1][:950]):return False
    return (valid_fix(start) and start.distance(ch.point(*LIFT))<6
            and fixes[0].distance(fixes[1])<1.6
            and all(valid_fix(g) and g.distance(top)<3 and 5<g.x-start.x<17
                    and abs(g.y-start.y)<6 for g in fixes)
            and all(departure(frame) for frame in frames))


def record():
    import collection
    return collection.load('教堂升跃')


def validate(m):
    if (not m or m.id!=TARGET or not m.walkable or m.item!='explore_grid'
            or m.dist(4968,612.8)>2):raise ValueError('只适配北教堂区 SP2283 的升跃装置')


def permitted(m):
    validate(m)
    ensure(st.progress().get(TARGET) not in ch.FINAL,'上次结果仍需核实或已完成')
    last=record()
    ensure(not last or (last.get('ticket') and complete(last,last['ticket'])),'上次升跃还需核验，未重按 F')


def complete(d,ticket):
    return bool(d.get('ticket')==ticket and d.get('target')==TARGET and d.get('phase')=='已登上层'
                and d.get('lift_verified') is True and d.get('departure_frames')==2)


def run(c,at,ticket):
    import field_runner
    from ash_flow import locator
    m=at.db.get(TARGET)
    validate(m)
    d=record()
    if complete(d,ticket):return '本次已核验上层落点'
    permitted(m)
    ref=reference()
    c.begin()
    f=ch.position(c,walk_only=True)
    ensure(valid_fix(f) and f.distance(ch.point(*LIFT))<6,'未处在升跃点附近')
    ensure(not field_runner.ready(c),'角色刚切换，停止并重新观察')
    key,meters=confirm(c,f,ref)
    permitted(m)
    d=dict(ticket=ticket,target=TARGET,start=[f.x,f.y],meters=meters,key=list(key),
           phase='升跃待核验',lift_verified=False,solved=False,collected=False)
    path=st.WORLD/'教堂升跃.json'
    st.write_json(path,d)
    c.tap('F',.105)
    c.hold(3.84)
    a=c.grab()
    c.hold(.34)
    b=c.grab()
    ensure(exploring(a) and exploring(b),'升跃后未回到探索页面')
    fixes=[locator().solve(frame[50:235,98:283]) for frame in [a,b]]
    ensure(landed(f,[a,b],fixes),'未连续确认上层落点与离开事件提示')
    g=ch.position(c,fixes[-1],walk_only=True)
    ensure(valid_fix(g) and g.distance(fixes[-1])<1.8,'登台后位置未稳定')
    d.update(phase='已登上层',last=[g.x,g.y],departure_frames=2,lift_verified=True)
    st.write_json(path,d)
    return '已确认升跃至上层，离开电网任务范围。未操作核心或宝箱'
