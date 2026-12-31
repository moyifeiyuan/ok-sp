"""Opt-in upper deck pickup after a bound hook and sighting. No throwing or dropping."""
import math,hashlib
from functools import lru_cache
from io import BytesIO
import numpy as np
import cv2
import atlas_store as st
import city_travel as ct
import collection as co
import chest_run as ch
import grid_lane as lane
import grid_hook as gh
import grid_grip as grip
import grid_catch as catch
import grid_scout as gs
import grid_vantage as gv
from client import Stop
from growth import ensure
from vision import Page,words

FILE='grid-grip-deck-v1.npz'
DIGEST='ff9ede2b5f23fe09dc6cefa4852c8933ee45819c0adf501a2f938017bca39c9e'
NAME='登台试抓-'+gh.TARGET
# Relative to the camera, the character is offset left of the centre ray.
FORWARD=9.59
RIGHT=2.21


@lru_cache(maxsize=1)
def masks(p,key,rev,digest,source):
    ensure(p.resolve()==p and 0<key[0]<8192,'抓取平台文件异常')
    with p.open('rb') as fp:raw=fp.read(8193)
    ensure(hashlib.sha256(raw).hexdigest()==digest,'抓取平台校验失败')
    with np.load(BytesIO(raw),allow_pickle=False) as db:
        support,views=db['support'],db['views']
        ensure(str(db['rev'])==rev and str(db['source'])==source
               and all(m.shape==(115,115) and m.dtype==bool for m in (support,views))
               and not np.any(views&~support),'抓取平台版本或区域不符')
    return support,views


def deck(data):
    ensure(data.get('id')==gh.TARGET and data.get('instance')==11261002,'未标定该目标的高台抓取')
    a=gv.area(data)
    ensure(a,'缺少高台地形')
    p=st.BASE/FILE
    try:
        s=p.stat()
        support,views=masks(p,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),st.REV,DIGEST,gv.DIGEST)
    except (ValueError,KeyError,OSError) as exc:raise Stop('无法读取高台地形') from exc
    a.h[~support]=-1
    a.views=views
    return a


def projection(a,f):
    dx,dy=a.origin[0]-f.x,a.origin[1]-f.y
    u,v=lane.direction(f.angle)
    return dx*u+dy*v,-dx*v+dy*u


def aim(a,angle):
    u,v=lane.direction(angle)
    return (a.origin[0]-FORWARD*u+RIGHT*v,a.origin[1]-FORWARD*v-RIGHT*u)


def focus(a,f):
    x,y=aim(a,f.angle)
    a.goals=a.views&((a.x-x)**2+(a.y-y)**2<=.55**2)
    ensure(a.goals.any(),'当前方向不能安全靠近高台核心')


def clear(a,f,walls):
    valid=a.mask(walls)
    p=a.position(f,valid)
    forward,right=projection(a,f)
    ensure(abs(forward-FORWARD)<=.96 and abs(right-RIGHT)<=.85 and
           (a.views[p] or np.any(a.views&((a.x-f.x)**2+(a.y-f.y)**2<=.5**2))),
           '高台抓取视角不匹配')
    u,v=lane.direction(f.angle)
    for lateral in (-.88,-.44,0,.44,.88):
        x,y=f.x-v*lateral,f.y+u*lateral
        ensure(lane.clear(a,valid,x,y,x+5.25*u,y+5.25*v),'抓取前方没有连续支撑，未操作')
    return True


def simulate(data,leg,angle,walls):
    from atlas_cv import Fix
    from dataclasses import replace
    a=deck(data)
    for yaw in (angle-2,angle,angle+2):
        for speed in (12,16,19):
            f=Fix(*leg['landing'][:2],yaw,1.37,25,.2)
            for _ in range(gv.LIMIT):
                focus(a,f)
                plan=a.route(f,walls)
                if len(plan[0])==1:
                    clear(a,f,walls)
                    break
                key,seconds=a.step(f,plan)
                u,v=lane.direction(f.angle+45*gs.KEYS.index(key))
                f=replace(f,x=f.x+u*speed*seconds,y=f.y+v*speed*seconds)
            else:raise Stop('登台后缺少可到达的试抓站位')


def centered(frames,ref):
    hits=[grip.candidate(im,ref) for im in frames]
    return bool(all(hits) and math.dist(*hits)<4)


def state():
    p=st.WORLD/(NAME+'.json')
    if not p.exists():return {}
    ensure(p.resolve()==p and p.is_file() and 0<p.stat().st_size<8192,'高台试抓记录异常')
    d=co.load(NAME)
    check=d.pop('checksum',None)
    ensure(ct.digest(d)==check and d.get('id')==gh.TARGET and d.get('deck')==DIGEST
           and d.get('phase') in ('抓取待核验','已握持核心'),'高台试抓断点不符')
    return d


def sight(m,route):
    row=co.load('观察核心-'+m.id)
    ensure(route.get('phase')=='已看到核心' and route.get('ticket')
           and gs.complete(row,m.id,route['ticket']) and ct.point(row.get('position'))
           and row.get('hook_source')==route['source'],'缺少本次登台后的双帧核心回执')
    return row


def prepare(at,m):
    ensure(m and m.id==gh.TARGET,'只支持已标定的中央环区电网')
    data=gs.layout(m)
    ensure(data,'缺少高台电网')
    a=deck(data)
    pin=catch.saved(m,data)
    _,leg,info,marker=gh.bind(at,m,reserved=pin)
    route=gh.saved()
    prior=state()
    ensure(not route or route.get('marker')==marker,'旧区或钩索凭据发生变化')
    if pin:
        row=sight(m,route)
        ensure(pin.get('hook_source')==route['source'] and pin.get('observer')==row['checksum']
               and pin.get('deck')==DIGEST and not pin.get('delivery') and type(pin.get('pose')) is list
               and len(pin['pose'])==3 and all(map(ct.number,pin['pose']))
               and ct.number(row.get('angle')) and lane.delta(pin['pose'][2],row['angle'])<=2
               and math.dist(pin['pose'][:2],row['position'])<=1
               and (not prior or prior.get('source')==pin['source']),'试抓记录与高台不匹配')
    else:
        ensure(not prior,'高台抓取凭据缺失，禁止重试')
        if route.get('phase')=='已看到核心':sight(m,route)
        else:gh.prepare(at,m)
    return a,data,leg,info,route,pin


def preview(at,m):
    a,data,leg,info,route,pin=prepare(at,m)
    d=dict(preview=True,task='GridPickup',target=m.id,inputs=0,verified=False,
           verify_only=bool(pin),stage=route.get('phase','街道'),solved=False,collected=False,
           grip_views=int(a.views.sum()),forward_px=FORWARD,right_px=RIGHT,
           drop_m=round((a.height(lane.cell(a,*leg['landing'][:2]))-data['points']['pedestal'][2])/100,2),
           scope='经街道和钩索到高台，画面和前方地面一致时最多一次左键试抓。持物后停止，不投掷或开箱。')
    if pin:d.update(stage=pin['phase'],source=pin['source'])
    elif route.get('phase')!='已看到核心':d['hook']=gh.preview(at,m)
    import grid_transfer
    d['transfer']=grid_transfer.preview(data,ch.paths.failed(),DIGEST,FORWARD,RIGHT,
                                        pin=pin,record=state() if pin else None,atlas=at)
    return d


class Upper:
    def __init__(self,at,m,a,data,route):
        self.at,self.m,self.a,self.data,self.route=at,m,a,data,route
        self.row=sight(m,route)
        self.extra=dict(deck=DIGEST,observer=self.row['checksum'],hook_source=route['source'])

    def check(self,at,m):
        pin=catch.saved(m,self.data)
        data,leg,info,marker=gh.bind(at,m,reserved=pin)
        ensure(marker==self.route['marker'] and gh.saved()==self.route and sight(m,self.route)==self.row
               and (not pin or all(pin.get(k)==v for k,v in self.extra.items())),'抓取时登台记录变化')
        return data

    def near(self,f,m,data):
        return (grip.lift.valid_fix(f) and math.dist(self.row['position'],(f.x,f.y))<=1
                and lane.delta(f.angle,self.row['angle'])<2 and clear(self.a,f,ch.paths.failed()))

    def distance(self,f,m,meters):
        p=self.a.position(f,self.a.h>=0)
        predicted=math.hypot(f.distance(m)/2.56,(self.a.height(p)-self.data['points']['chest_frame'][2])/100)
        return type(meters) is int and 0<meters<=45 and abs(predicted-meters)<=2.25

    def holding(self,c,m,data,profile):
        pin=catch.saved(m,data)
        x,y,angle=pin['pose']
        u,v=lane.direction(angle)
        valid=self.a.mask(ch.paths.failed())
        def read(frame,f):
            dx,dy=f.x-x,f.y-y
            ensure(-.42<=dx*u+dy*v<=5.25 and abs(dy*u-dx*v)<=.88
                   and lane.delta(f.angle,angle)<3 and lane.clear(self.a,valid,x,y,f.x,f.y),
                   '抓取后角色偏离高台安全区域，不重试')
            ensure(catch.prism.visible(frame,profile) and grip.carried(frame)
                   and not ch.grid_departure(frame),'未确认高台电激核心握持')
            page=Page(words(frame,(1640,903,1919,1070),1.0))
            page.guard()
            ensure(catch.prism.hold_controls(frame,page),'持物操作栏不符')
            n=grip.meters(frame)
            ensure(n is None or self.distance(f,m,n),'握持时任务距离有冲突')
            return n
        prev=None
        for _ in range(5):
            im=c.grab().copy()
            f=grip.fix(im)
            n=read(im,f)
            if prev:
                old,g,k=prev
                ensure(grip.stable(old,im,g,f) and f.distance(g)<.55,'持物定位或画面不稳定')
                if k is not None and n is not None:
                    ensure(k==n,'持物任务距离变化')
                    return f,n
            prev=im,f,n
            c.hold(.2)
        raise Stop('持物任务距离未连续读到，保留试抓记录')


def complete(at,m,ticket):
    d=state()
    if not ticket or d.get('ticket')!=ticket or d.get('phase')!='已握持核心':return False
    if not m or m.id!=gh.TARGET:return False
    a,data,leg,info,route,pin=prepare(at,m)
    return bool(pin and pin.get('confirmed')==ticket and pin['phase']=='held' and d.get('source')==pin['source']
                and d.get('observer')==route['observer'] and d.get('hook_source')==route['source']
                and d.get('gripped') is True and d.get('confirmed_frames')==2
                and d.get('solved') is False and d.get('collected') is False)


def run(c,at,m,ticket):
    a,data,leg,info,route,pin=prepare(at,m)
    ref=None if pin else grip.references()
    if not pin and route.get('phase')!='已看到核心':
        # A successful hook checkpoint remains owned by that original receipt.
        msg=gh.run(c,at,m,ticket,pickup=True)
        a,data,leg,info,route,pin=prepare(at,m)
        if route.get('phase')!='已看到核心':return msg
    if info:co.hold.verify_anchor(at,info,c.cancel)
    policy=Upper(at,m,a,data,route)
    profile=catch.prism.profile()
    c.begin()
    d=dict(id=m.id,ticket=ticket,grab=True,carry=False,source=pin['source'] if pin else ticket,
           meters=policy.row['meters'],solved=False,collected=False,**policy.extra)
    def save(phase):
        d.update(phase=phase)
        st.write_json(st.WORLD/(NAME+'.json'),dict(d,checksum=ct.digest(d)))
    if pin:
        save('抓取待核验')
        return catch.verify(c,at,m,d,data,profile,save,policy=policy)
    ensure(not state() and not catch.prism.visible(c.grab(),profile),'已有抓取记录或已经持物')
    return catch.take(c,at,m,d,data,profile,ref,save,policy=policy)
