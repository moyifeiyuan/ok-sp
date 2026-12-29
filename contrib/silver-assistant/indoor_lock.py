"""Room guidance from a live tracked lockbox marker, independent of surface SIFT."""
import math,re
from client import cv2,np,Stop
from vision import exploring,Page,words
from growth import ensure

def marker(a):
    # Pink filled diamond inside a hollow one. Ignore blue story markers.
    b,g,r=cv2.split(a[140:924,202:1718].astype(np.int16))
    mask=((r>208)&(g>150)&(r>g+11)&(r>b+3)&(b>g+1)).astype(np.uint8)
    y,x=np.mgrid[-15:16,-15:16]
    radius=np.abs(y)+np.abs(x)
    icon=((radius<=6)|((radius>=12)&(radius<=14))).astype(np.uint8)
    peaks=cv2.matchTemplate(mask,icon,cv2.TM_CCORR_NORMED)
    _,top,_,(u,v)=cv2.minMaxLoc(peaks)
    if top<.76:return None
    peaks[max(v-18,0):v+19,max(0,u-18):u+19]=0
    if peaks.max()>.70:return None
    return u+217,v+155

def range_of(a,zoom=1.5):
    if not exploring(a):return
    page=Page(words(a,(5,320,590,536),zoom))
    page.guard()
    if not (page.find('觅闻锁箱') and page.any('解开保险箱的密码')):return
    values=[int(w.s[:-1]) for w in page.items if 80<w.x<180 and 474<w.y<511
            and w.score>.51 and re.fullmatch(r'[0-9]{1,2}m',w.s)]
    if len(values)==1 and values[0]<=25:return values[0]

def observe(c):
    observations=[]
    for z in (1.5,1.8,2.,1.6,1.9):
        a=c.grab()
        m=marker(a)
        d=range_of(a,z)
        if m and d is not None:
            if observations:
                old=observations[-1]
                if old[0]==d and math.dist(old[1],m)<=12:return d,m
            observations.append((d,m))
        c.hold(.12)
    raise Stop('室内没有核实到同一锁箱标记和距离')


NO_FIX='没有获得连续稳定的地面定位，未继续'

def entry(m):
    # Require the known street-to-warehouse transition from the live puzzle
    # checkpoint. The regional surface fix is not a valid indoor position.
    import atlas_store as store, json,time
    if m.id!='SP3556' or m.item!='chest_safe' or m.dist(2309,581)>2:return False
    nav,fix=store.WORLD/'机关寻路.json',store.WORLD/'上次定位.json'
    if not (nav.is_file() and fix.is_file()):return False
    d=json.loads(nav.read_text('utf8'))
    f=json.loads(fix.read_text('utf8'))
    return (d.get('mode')=='puzzle' and d.get('phase')=='寻路' and d.get('target')==m.id
            and d.get('last')==[f.get('x'),f.get('y')] and 0<=time.time()-f['at']<=600
            and 2248<=f['x']<=2268 and 586<=f['y']<=604 and f['error']<=1.1
            and f['count']>=9 and d.get('leg') is not None and d['leg'][0]>f['x']+3)

def steering(d,m):
    x,y=m
    if not 2<=d<=20:return
    if y>=728:
        k='S' if abs(x-960)<110 else 'SA' if x<960 else 'SD'
    elif x<455:k='A'
    elif x>1465:k='D'
    else:k='W' if abs(x-960)<320 else 'WA' if x<960 else 'WD'
    return k,min(.82,max(.16,(d-1)*(.16 if d<=4 else .123)))

def near(c,m):
    ensure(entry(m),'没有核对到对应仓库入口')
    d,_=observe(c)
    ensure(d<=2,'室内锁箱已不在交互距离')

def approach(c,m,save):
    from field_runner import ready
    from safe_task import prompt
    from atlas_store import progress
    from chest_run import FINAL
    ensure(entry(m),'缺少仓库入口实测记录')
    ready(c)
    last=None
    for i in range(8):
        d,pos=observe(c)
        ensure(entry(m) and progress().get(m.id) not in FINAL,'入口或开箱状态已变化')
        if d<=2 and prompt(c.grab(),m):
            save('室内到达',distance=d)
            return
        ensure(last is None or d<last,'室内没有继续接近，停止走位')
        move=steering(d,pos)
        ensure(move and i<7,'室内目标不明确或步数已满')
        key,secs=move
        save('室内寻路',distance=d,indoor_step=i+1,move=key)
        c.log(f'仓库锁箱 {d} 米  {key} {secs:.2f} 秒')
        fresh=c.grab()
        spot=marker(fresh)
        ensure(exploring(fresh) and spot and math.dist(pos,spot)<=15,'室内标记变化')
        c.walk(key,secs)
        c.hold(.83)
        last=d


def facing_exit(a,n,w):
    if not exploring(a):return False
    return all(float(cv2.matchTemplate(roi,t,cv2.TM_CCOEFF_NORMED).max())>.90
               for t,roi in [(n,a[109:134,99:124]),(w,a[207:232,156:181])])

def landmark(a,zoom=1.8):
    page=Page(words(a,(2,210,489,361),zoom))
    page.guard()
    titles=[w.s for w in page.items if 237<=w.y<=264 and len(w.s)>=4 and w.score>.66]
    values=[int(w.s[:-1]) for w in page.items if 310<=w.y<=339 and w.score>.55 and
            re.fullmatch(r'[1-9][0-9]{1,3}m',w.s)]
    if len(titles)==len(values)==1:return titles[0],values[0]

def waypoint(c):
    prev=None
    for scale in (1.8,1.5,2.2,1.9):
        a=c.grab()
        ensure(exploring(a),'离开仓库时界面变化')
        pos=landmark(a,scale)
        if pos and pos==prev:return pos
        prev=pos
        c.hold(.15)
    raise Stop('未能核对出口方向的地标距离')

def leave(c,m,ticket):
    # Entrance-specific, user-local compass calibration. Only retrace after
    # confirming the very same warehouse reward. A new task may not use this.
    import atlas_store as store,json,time
    from ash_flow import near_map
    from atlas_walk import remember
    from field_runner import ready
    from safe_task import tracked
    path=store.WORLD/'仓库出口.npz'
    log=store.WORLD/'开箱记录.json'
    ensure(m.id=='SP3556' and m.dist(2309,581)<2 and path.is_file() and log.is_file(),'没有标定此仓库出口')
    row=json.loads(log.read_text('utf8')).get(m.id,{})
    ensure(ticket and row.get('ticket')==ticket and 0<=time.time()-row.get('at',0)<600 and
           store.progress().get(m.id)=='已确认','本轮未确认此仓库奖励')
    with np.load(path,allow_pickle=False) as z:
        n,w=z['n'],z['w']
    ensure(all(a.shape==(17,17,3) and a.dtype==np.uint8 and a.std()>9 for a in (n,w)),'出口参照异常')
    local=near_map(2280,600)
    record=store.WORLD/'仓库返程.json'
    old=json.loads(record.read_text('utf8')) if record.is_file() else {}
    if old.get('ticket')!=ticket:old={}
    ensure(not old.get('returned'),'本次已出仓库')
    previous=old.get('landmark')
    for i in range(old.get('step',0),8):
        a=c.grab()
        ensure(exploring(a),'离开仓库时游戏状态变化')
        try:f=local.fix(a)
        except Stop:pass
        else:
            f=local.stable(c)
            ensure(math.hypot(f.x-2256,f.y-597)<36,'出门后没有确认原街道位置')
            remember(f)
            store.write_json(record,dict(ticket=ticket,step=i,returned=True))
            return f
        ensure(i<7 and facing_exit(a,n,w) and not tracked(a),'仓库方向或追踪状态已改变')
        ready(c)
        here=waypoint(c)
        if previous:
            ensure(here[0]==previous[0] and 1<=here[1]-previous[1]<=7,'地标发生变化或出口受阻')
        previous=here
        ensure(facing_exit(c.grab(),n,w),'仓库朝向已变化')
        c.log(f'原路离开仓库 第 {i+1} 步 地标 {here[1]} 米')
        store.write_json(record,dict(ticket=ticket,step=i+1,landmark=here))
        c.walk('S',.76)
        c.hold(.55)
