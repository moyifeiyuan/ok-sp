"""SP2283 western parasol to the scaffold and the electric core.

GridGrip ends only on two fresh holding frames. Never throws or resets a puzzle.
"""
import math
import time
from client import cv2,np,Stop
import atlas_store as st
import chest_run as ch
import grid_canopy as canopy
import grid_lift as lift
import grid_core as core
import field_camera as cam
import field_runner
import prism_task as prism
from ash_flow import locator
from background import held_keys
from growth import ensure
from vision import exploring,Page,words,same_spot,Word

TARGET=lift.TARGET
FILE='西台飞行'
STOPS=((4946.17,628.89,116.3,1.05,2.3),(4971.97,638.42,107.05,1.9,5),
       (4972,637.3,107,1.9,5),(4969.5,636,107,1.28,4),
       (4965.8,635.8,100.7,1.63,5),(4966,638,100.7,1.34,5),
       (4958.75,636.7,88.5,2.4,5),(4957.5,635.74,88.33,1.25,3))
PENDING=('飞行待核验','下马待核验','越过核心待核验','后跳待核验','抓取待核验')


def references():
    p=st.WORLD/(FILE+'.npz')
    ensure(p.is_file() and p.resolve()==p and p.stat().st_size<3800000,'缺少西台飞行标定')
    ref={}
    with np.load(p,allow_pickle=False) as data:
        for k,shape in [('float',(66,95,3)),('ride',(27,71,3)),('jump',(16,90,3)),
                        ('walk',(75,79,3)),('box',(194,188,3)),('deck',(8,420,927))]:
            a=data[k]
            ensure(a.dtype==np.uint8 and a.shape==shape and a.std()>12,'飞行标定无效')
            ref[k]=a
    return ref


def near(f,i):
    x,y,yaw,d,delta=STOPS[i]
    return lift.valid_fix(f) and f.distance(ch.point(x,y))<d and abs(cam.error(yaw,f.angle))<delta


def deck(a,f,ref,i):
    if not near(f,i):return False
    dx=17*cam.error(f.angle,STOPS[i][2])
    return core.landmark(a,ref['deck'][i],(951-dx,250),155,reprojection=7)


def fix(a):
    f=locator().solve(a[50:235,98:283])
    ensure(lift.valid_fix(f),'飞行路线小地图不稳定')
    return f


def stable(a,b,f,g):
    return (not np.array_equal(a[:950],b[:950]) and f.distance(g)<1.23
            and abs(cam.error(g.angle,f.angle))<1.8)


def icon(region,t):
    return float(cv2.matchTemplate(region,t,cv2.TM_CCOEFF_NORMED).max())


def flying(a,ref):
    return icon(a[790:900,1760:1880],ref['float'])>.78


def ride(a,ref):
    return (not exploring(a) and not flying(a,ref)
            and icon(a[848:889,1790:1881],ref['ride'])>.84)


def hint(a,ref):
    return icon(a[968:1020,1755:1890],ref['jump'])>.83


def pair(c,test):
    prev=None
    for _ in range(2):
        a=c.grab()
        f=fix(a)
        if prev is not None:ensure(stable(prev,a,g,f),'画面重复或站位变化')
        test(a,f)
        prev,g=a,f
        c.hold(.13)
    return a,f


def walking(c,ref,i):
    def test(a,f):
        ensure(exploring(a) and deck(a,f,ref,i),f'脚手架第 {i} 处楼层或朝向不符')
    return pair(c,test)[1]


def prepare(c,ref,f):
    f=canopy.check(c,f,canopy.references(),7)
    for xy in ((4945.7,627.2),(4945.6,629.35)):
        q=ch.point(*xy)
        f=cam.drift(c,f,q,lambda p:4939<p.x<4949 and 622<p.y<632,tol=1.12,limit=4)
        ensure(f.distance(q)<1.45,'伞沿受阻')
    return walking(c,ref,0)


def glide(c,ref):
    c.world()
    with held_keys(c,'W'):
        c.hold(.08)
        start=time.monotonic()
        with held_keys(c,'D'):
            with held_keys(c,' '):c.hold(.145)
            c.hold(.16)
        c.hold(.06)
        first=None
        while time.monotonic()-start<1.06:
            a=c.grab()
            if not hint(a,ref):
                first=None
                continue
            if first is not None and not np.array_equal(first[:950],a[:950]):
                ensure(time.monotonic()-start<1.12,'错过飞行时机')
                with held_keys(c,' '):c.hold(.175)
                break
            first=a
        else:raise Stop('未连续看到飞行提示')
        c.hold(.04)
    ensure(flying(c.grab(),ref),'未核实上浮和下降提示，停止空中转向')
    with held_keys(c,'WA',interval=.016):c.hold(.255)
    c.hold(5.3)


def dismount(c,ref,save):
    def test(a,f):
        ensure(ride(a,ref) and deck(a,f,ref,1),'坐骑未稳定落在核心一侧的木板上')
        p=Page(words(a,(1640,755,1919,1040),1.8))
        p.guard()
        ensure(all(p.any(k) for k in ('下马','冲刺','缓行')) and not p.any('上浮','下降','飞行'),
               '未核实地面骑乘状态')
    a,f=pair(c,test)
    b=c.grab()
    ensure(ride(b,ref) and near(fix(b),1) and same_spot(a,b,(1830,868),36,13),'下马前画面变化')
    save('下马待核验',f)
    c.tap('V',.11)
    c.hold(1.65)
    return walking(c,ref,2)


def hop(c,f,save,stage,seconds):
    c.world()
    save(stage,f)
    with held_keys(c,'S',interval=.055):
        with held_keys(c,' '):c.hold(.14)
        c.hold(seconds)
    c.hold(1.45)


def approach(c,f,ref,i,save):
    def shift(f,x,y,tol):
        return cam.drift(c,f,ch.point(x,y),lambda p:4953<p.x<4977 and 632<p.y<641,tol=tol,limit=4)
    if i==2:
        save('木板落地',f)
        f=shift(f,4968.7,636.3,.8)
        if not near(f,3):
            ensure(4967.8<f.x<4971 and abs(f.y-636)<1.5,'核心位置偏离')
            shift(f,4967.8,635.6,.95)
        f=walking(c,ref,3)
        i=3
    if i==3:
        hop(c,f,save,'越过核心待核验',.55)
        f=walking(c,ref,4)
        i=4
    if i==4:
        save('调整后跳位置',f)
        shift(f,4965.8,638.8,.69)
        f=walking(c,ref,5)
        i=5
    if i==5:
        hop(c,f,save,'后跳待核验',.41)
        f=walking(c,ref,6)
        i=6
    if i==6:
        save('校准木板站位',f)
        if f.x>4958.1:f=shift(f,4955.65,635.96,.85)
        ensure(4956<f.x<4959.5 and abs(f.y-636.6)<1.5,'木板西端偏移')
        if f.y>636.38:c.walk('A',.139)
        f=walking(c,ref,7)
    save('核对核心',f)
    return f

def gold(a):
    h,s,v=cv2.split(cv2.cvtColor(a,cv2.COLOR_BGR2HSV))
    return (h>=17)&(h<35)&(s>85)&(v>182)


def aligned(a,ref):
    if exploring(a):return candidate(a,ref)


def candidate(a,ref):
    r=cv2.matchTemplate(a[175:940,320:1640],ref['box'],cv2.TM_CCOEFF_NORMED)
    _,v,_,(x,y)=cv2.minMaxLoc(r)
    r[max(0,y-45):y+46,max(0,x-78):x+79]=0
    x,y=x+414,y+272
    if v>.74 and r.max()<.6 and abs(x-960)<26 and 630<=y<=670:
        if gold(a[y-59:y+51,x-53:x+54]).sum()>1050:return x,y


def carried(a):
    # Check a moving glass rim in all four quadrants as well as the yellow core.
    patch=a[410:680,835:1085]
    b,g,r=cv2.split(patch.astype(np.float32))
    cold=(b>171)&(b>=g*1.012)&(b>=r*1.018)&(r>105)&(g>118)
    h,s,v=cv2.split(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV))
    return bool(((h>=15)&(h<36)&(s>64)&(v>168)).sum()>310 and cold.sum()>3800
                and min(cold[:120,:125].sum(),cold[:120,125:].sum(),
                        cold[120:,:125].sum(),cold[120:,125:].sum())>570)


def meters(a):
    # The P icon can merge into the reset label. Filter only known decorations.
    def row(w):return 82<=w.x<=175 and 506<=w.y<=537
    for z in (1.55,1.8,2.1):
        items=words(a,(8,372,553,589),z)
        cleaned=[]
        for w in items:
            text=w.s
            if 541<=w.y<=569 and text=='P按下重置':text=text[1:]
            if 82<=w.x<=175 and 506<=w.y<=537:text=text.rstrip('#*')
            cleaned.append(Word(text,w.x,w.y,w.score))
        d=ch.grid_distance(Page(cleaned))
        large=[w for w in cleaned if row(w)]
        if len(large)>1:return
        tight=words(a,(72,499,175,544),2.1)
        if len(tight)>1:return
        if large and tight and large[0].s.rstrip('.').replace('l','1')!=tight[0].s.rstrip('.').replace('l','1'):
            if any(s.s.endswith('m') and s.s[:-1].isdigit() for s in tight):return
            if any(s.s.endswith('m') and s.s[:-1].isdigit() for s in large):return
            continue
        if d is not None:return d
        if tight and row(tight[0]):
            d=ch.grid_distance(Page([w for w in cleaned if not row(w)]+tight))
            if d is not None:return d


def holding(c,profile):
    last=[]
    def test(a,f):
        ensure(4954<f.x<4976 and 633<f.y<641 and abs(cam.error(f.angle,88))<6,
               '握持位置超出木板')
        ensure(prism.visible(a,profile) and carried(a),'没有确认液银连接的金色核心')
        page=Page(words(a,(1640,903,1919,1070),1.0))
        ensure(prism.hold_controls(a,page),'握持操作栏不完整')
        d=meters(a)
        ensure(d is not None and 9<=d<=16 and (not last or last[0]==d) and not ch.grid_departure(a),
               '未核实电网任务及距离')
        last.append(d)
    _,f=pair(c,test)
    return f,last[0]


def grab(c,ref,profile,save):
    hits=[]
    def test(a,f):
        hit=aligned(a,ref)
        ensure(near(f,7) and hit and (not hits or math.dist(hit,hits[0])<4),'金色核心未稳定对准')
        ensure(lift.objective(a)==12 and not ch.grid_departure(a),'未核实脚手架上的电网任务')
        hud=Page(words(a,(1580,700,1917,990),1.8))
        hud.guard()
        ensure(hud.find('抓取',region=(1800,764,1846,800),minimum=.61)
               and hud.find('观察',region=(1800,810,1846,840),minimum=.5)
               and cam.match(a[769:844,1797:1876],ref['walk'])>.965
               and not hud.any('放下','投掷'),'抓取操作栏变化')
        hits.append(hit)
    a,f=pair(c,test)
    p=Page(words(a,(333,170,1652,855),1.05))
    p.guard()
    ensure(not p.any('交谈','翻找','确认','领取','开启','放下','拾取','调查','支付','投掷',
                     '对话','传送','重置','挑战'),'周围有其他交互')
    x,y=hits[-1]
    with c.scene_interval():
        b=c.grab()
        hit=aligned(b,ref)
        ensure(hit and math.dist(hit,hits[-1])<4 and same_spot(a,b,(x,y-82),80,14)
               and near(fix(b),7),'抓取前核心或角色位置变化')
        save('抓取待核验',f)
        try:
            c.button('L',True)
            start=time.monotonic()
            for _ in range(12):
                c.hold(.107)
                if prism.visible(c.grab(),profile) or time.monotonic()-start>1.39:break
        finally:c.button('L',False)
    c.hold(.8)


def record():
    import collection
    return collection.load('电网握持')


def complete(d,ticket):
    return bool(ticket and d.get('ticket')==ticket and d.get('target')==TARGET
                and d.get('phase')=='核心握持已核实' and d.get('gripped') is True and d.get('frames')==2
                and d.get('solved') is False and d.get('collected') is False)


def resume(last,i):
    # Never replay an irreversible input merely because the job ID changed.
    phase=last.get('phase')
    if phase in ('抓取待核验','核心握持已核实'):raise Stop('需复核上次握持，未重复抓取')
    if phase in PENDING:
        expected={'飞行待核验':(1,2),'下马待核验':(2,),'越过核心待核验':(4,),'后跳待核验':(6,7)}
        ensure(i in expected[phase],'未确认上次操作的落点，停止重复按键')


def run(c,at,ticket):
    lift.permitted(at.db.get(TARGET))
    last=record()
    profile=prism.profile()
    c.begin()
    a=c.grab()
    d=dict(ticket=ticket,target=TARGET,gripped=False,solved=False,collected=False,history=[])
    def save(phase,f,**kw):
        d['history'].append([phase,f.x,f.y,f.angle])
        d.update(phase=phase,last=[f.x,f.y],**kw)
        st.write_json(st.WORLD/'电网握持.json',d)
        c.log(phase)
    d['already_held']=prism.visible(a,profile)
    if not d['already_held']:
        ref=references()
        f=fix(a)
        cam.observer()
        ensure(field_runner.profile().is_file(),'缺少跑图角色标定')
        if ride(a,ref) and near(f,1):
            i=1
        else:
            ensure(exploring(a),'不在可确认的探索或握持界面')
            places=[j for j in (7,6,5,4,3,2,0) if near(f,j) and deck(a,f,ref,j)]
            if places:i=places[0]
            else:
                ensure(canopy.near(f,7),'请从西台伞面或已核实的核心木板检查点开始')
                i=-1
        resume(last,i)
        d['start_node']=i
        if i!=1:ensure(not field_runner.ready(c),'跑图角色变化')
        if i<0:
            f=prepare(c,ref,f)
            i=0
        elif i!=1:f=walking(c,ref,i)
        if i==0:
            save('飞行待核验',f)
            glide(c,ref)
            i=1
        if i==1:
            f=dismount(c,ref,save)
            ensure(not field_runner.ready(c),'下马后角色变化')
            i=2
        approach(c,f,ref,i,save)
        lift.permitted(at.db.get(TARGET))
        grab(c,ref,profile,save)
    f,dist=holding(c,profile)
    save('核心握持已核实',f,gripped=True,frames=2,meters=dist)
    return '已核实电激核心握持，尚未送至底座或开箱'
