"""Street to hook to upper electric-core observation, explicit opt-in only."""
import base64,math
from dataclasses import replace
import cv2
import numpy as np
import atlas_store as st
import chest_hook as hook
import chest_run as ch
import city_entry as ce
import city_travel as ct
import collection as co
import grid_batch,grid_prize
import grid_lane as lane
import grid_vantage as gv
import grid_scout as scout
import hook_map,hook_scout
import prism_task as prism
from atlas_cv import Fix
from client import Stop
from growth import ensure
from landmark_memory import describe,same_view

TARGET='SP2306'
KEY='10120'
NAME='电网钩索-'+TARGET
GATE='hook10120'
ISSUED='钩索待核验'
FLAGS={'hooks':True,'travel':True}


def scope(at,m,box):
    old=co.load('宝箱巡查')
    safe=co.load('锁箱任务')
    log=co.load('开箱记录')
    done=st.progress()
    active=co.load(co.hold.NAME)
    ensure(not any(row.get(k) for row in (active,old) for k in
                   ('hook_leg','hook_watch','street_leg','grid_leg','uncertain'))
           and not active.get('pending'),'已有其他转场或开箱待核实')
    pending=co.unresolved(done,log,old,safe)
    if not pending:return
    info=co.hold.scope(at,done,log,old,safe,pending)
    ensure(info and grid_batch.permitted(at,m,box,info),'旧区待核验记录未隔离')
    return info


def bind(at,m,*,reserved=None):
    ensure(m and m.id==TARGET,'缺少对应电网的街道钩索入口')
    data=gv.check(at,m,reserved=reserved)
    pair=gv.chain.binding(at,m)
    ensure(pair and pair[1]==data,'电网对应关系变化')
    box,_,link=pair
    grid_prize.available(box)
    ensure(not grid_prize.read(m.id),'已有开箱断点，禁止重复挂钩')
    info=scope(at,m,box)
    rows=[r for r in hook_map.index() if r[0]==KEY]
    ensure(len(rows)==1,'缺少唯一钩索配置')
    _,kind,aim,landing=rows[0]
    leg=dict(setup=KEY,aim=list(aim),landing=list(landing))
    marker=ct.digest([1,m.id,box.id,link,data['instance'],leg,kind,ce.GATES[GATE],
                      st.REV,ce.city.DIGEST,ce.HOOK_HASH,gv.DIGEST,scout._INDEX,
                      gv.chain.DIGEST,hook_map._SHA,info])
    return data,leg,info,marker


def saved():
    p=st.WORLD/(NAME+'.json')
    if not p.exists():return {}
    ensure(p.is_file() and p.resolve()==p and 0<p.stat().st_size<128000,'电网钩索记录路径异常')
    try:
        d=co.load(NAME)
        value=d.pop('checksum',None)
        ensure(value==ct.digest(d) and d.get('phase') in ('街道','入口',ISSUED,'登台','已看到核心')
               and d.get('source') and d.get('ticket') and d.get('grid')==TARGET
               and d.get('setup')==KEY,'电网钩索记录校验失败')
        if d['phase'] in (ISSUED,'登台','已看到核心'):
            ensure(type(d.get('issued')) is str and d['issued'],'缺少钩索操作凭据')
        else:ensure('issued' not in d and 'features' not in d and 'landing' not in d,'已有钩索记录，禁止重复按键')
        if d['phase'] in ('登台','已看到核心'):ensure(ct.point(d.get('landing')),'缺少登台位置')
        if d['phase']=='已看到核心':ensure(d.get('observer'),'缺少核心观察凭据')
        return d
    except (TypeError,ValueError,RecursionError) as exc:raise Stop('电网钩索记录损坏') from exc


def write(d):
    st.write_json(st.WORLD/(NAME+'.json'),dict(d,checksum=ct.digest(d)))


def status(d):
    return {k:d[k] for k in ('phase','grid','setup','source','ticket','street_result','landing','observer') if k in d}


def prepare(at,m):
    data,leg,info,marker=bind(at,m)
    d=saved()
    ensure(not d or d.get('marker')==marker,'钩索断点、旧区或地图变化，未重试')
    local=co.load('观察核心-'+m.id)
    if local.get('phase')=='短步前':
        ensure(d.get('phase')=='登台' and local.get('hook_source')==d['source'],'有未结束的核心观察短步')
    return data,leg,info,marker,d


def preview(at,m):
    data,leg,info,marker,d=prepare(at,m)
    phase=d.get('phase','街道')
    result=dict(leg,phase=phase,inputs=0,verified=False,gate=list(ce.GATES[GATE][-1]),
                facing=-136,can_grip=False,checkpoint=status(d),isolation=info)
    if phase=='街道':
        j=ce.Journey(at,GATE,d,marker)
        result['street']=j.preview(ce.previous())
    if phase==ISSUED:result.update(next_step='verify_landing',reissue=False)
    return result


def simulate(a,land,angle,walls):
    for speed in (12,16,19):
        f=Fix(*land[:2],angle,1.37,25,.2)
        for step in range(gv.LIMIT):
            plan=a.route(f,walls)
            if len(plan[0])==1:break
            key,seconds=a.step(f,plan)
            u,v=lane.direction(f.angle+45*scout.KEYS.index(key))
            f=replace(f,x=f.x+u*seconds*speed,y=f.y+v*seconds*speed)
        else:raise Stop('落点到核心的步数不足')


class Pad:
    def __init__(self,a,leg,walls):
        self.a=a
        self.leg=leg
        self.mask=a.mask(walls)
        self.safe_mask=cv2.distanceTransform(self.mask.astype('uint8'),cv2.DIST_L2,5)>1.4

    def safe(self,x,y):
        p=lane.cell(self.a,x,y)
        u,v,z=self.leg['landing']
        return (lane.inside(self.a,p) and self.safe_mask[p] and abs(self.a.height(p)-z)<=36
                and lane.clear(self.a,self.mask,x,y,u,v))


def approach(f,leg):
    ensure(hook.good(f) and math.dist((f.x,f.y),ce.GATES[GATE][-1])<=1.5
           and math.dist((f.x,f.y),leg['landing'][:2])>16
           and 12<=math.dist((f.x,f.y),leg['aim'][:2])<=32
           and abs(hook_map.bearing(f,leg['aim']))<=26
           and hook_scout.corridor(leg['aim'],f,KEY,hook_map.index()),
           '钩点、街道位置或方向不符，未按 F')


def encode(im):
    view=describe(im)
    ensure(view is not None,'起点地标不足')
    p,q=view
    ensure(64<=len(p)<=1400 and p.shape==(len(q),2) and p.dtype==np.float32
           and q.shape==(len(p),32) and q.dtype==np.uint8,'起点地标格式异常')
    return base64.b64encode(p.tobytes()+q.tobytes()).decode('ascii')


def decode(record):
    try:raw=base64.b64decode(record,validate=True)
    except (TypeError,ValueError) as exc:raise Stop('转场地标损坏') from exc
    n=len(raw)//40
    ensure(64<=n<=1400 and n*40==len(raw),'转场地标长度异常')
    xy=np.frombuffer(raw[:8*n],np.float32).reshape(n,2)
    ensure(np.isfinite(xy).all() and (xy>=0).all() and (xy<[960,488]).all(),'地标坐标无效')
    return xy,np.frombuffer(raw[8*n:],np.uint8).reshape(n,32)


def observe_hook(c,leg,profile):
    a,b,f,g=hook.pair(c)
    approach(f,leg)
    approach(g,leg)
    ensure(all(not prism.visible(im,profile) for im in (a,b)),'正在持物，禁止挂钩')
    spot=hook.match(a,b,f,g,KEY)
    ensure(spot,'没有唯一可见且无其他交互的钩索，未挂钩')
    return b,g,spot


def issue(c,d,a,leg,guard,profile,*,pickup_data=None):
    import field_runner
    from vision import same_spot
    ensure(not field_runner.ready(c),'跑图角色已切换，需复核入口')
    prev,f,spot=observe_hook(c,leg,profile)
    walls=ch.paths.failed()
    ensure(Pad(a,leg,walls).safe(*leg['landing'][:2]),'上层地面缺失或受阻')
    for angle in (f.angle-3,f.angle,f.angle+3):simulate(a,leg['landing'],angle,walls)
    if pickup_data:
        import grid_pickup
        grid_pickup.simulate(pickup_data,leg,f.angle,walls)
    last,g,final=observe_hook(c,leg,profile)
    ensure(f.distance(g)<.7 and lane.delta(f.angle,g.angle)<1.5 and math.dist(spot,final)<3
           and not np.array_equal(prev,last) and same_view(describe(prev),describe(last)),
           '入口画面变化，未挂钩')
    guard()
    ensure(ch.paths.failed()==walls,'出现新的受阻点')
    raw=encode(last)
    ref=prism.with_key(profile)
    img=c.grab()
    h=hook.locator().fix(img)
    approach(h,leg)
    loc=prism.hook_at(img,ref,region=(40,10,1878,951))
    ensure(loc and math.dist((loc[0]+31,loc[1]+69),final)<2 and h.distance(g)<.65
           and lane.delta(h.angle,g.angle)<1.25 and hook.unopposed(img)
           and not prism.visible(img,profile) and not np.array_equal(last[:980],img[:980])
           and same_spot(last,img,(loc[0]+34,loc[1]+14),33,14)
           and [q['setup'] for q in hook_map.plausible(h,final[0])]==[KEY],
           '按键前钩索或位置变化，未操作')
    guard()
    c.check()
    d.update(phase=ISSUED,before=[h.x,h.y,h.angle],features=raw,issued=d['ticket'])
    write(d)
    # From this point on, retries can only verify the landing. Never reissue F.
    c.tap('F',.135)
    c.hold(4.1)


def verify(c,d,m,a,data,leg,profile):
    pos=d.get('before')
    ensure(type(pos) is list and len(pos)==3 and all(map(ct.number,pos)) and d.get('issued'),
           '缺少钩索起点凭据')
    before=Fix(*pos,1.37,23,.2)
    approach(before,leg)
    earlier=decode(d.get('features'))
    first,second,f,g=hook.pair(c)
    walls=ch.paths.failed()
    hook.confirm_landing(Pad(a,leg,walls),leg,before,earlier,first,second,f,g)
    h,meters,frames=gv.observe(c,m,a,data,profile)
    ensure(g.distance(h)<.6 and lane.delta(g.angle,h.angle)<2 and same_view(describe(second),describe(frames[-1])),
           '登台后地标或任务变化')
    a.route(h,walls)
    d.pop('features')
    d.update(phase='登台',landing=[h.x,h.y],meters=meters)
    write(d)


def run(c,at,m,ticket,*,pickup=False):
    data,leg,info,marker,d=prepare(at,m)
    ensure(d.get('phase')!='已看到核心','已完成钩索观察，未再次挂钩')
    if info:co.hold.verify_anchor(at,info,c.cancel)
    a=gv.area(data)
    profile=prism.profile()
    c.begin()
    ensure(saved()==d and bind(at,m)[-1]==marker,'启动前电网钩索记录变化')
    if not d:
        d=dict(grid=m.id,setup=KEY,source=ticket,phase='街道',marker=marker)
    d.update(ticket=ticket)
    write(d)
    def guard():
        c.check()
        ensure(saved()==d and bind(at,m)[-1]==marker,'电网钩索断点或目标已变化')
    if d['phase']=='街道':
        journey=ce.Journey(at,GATE,d,marker)
        journey.run(c,at,ticket,guard,lambda:write(d))
        journey.finish()
        d.update(phase='入口')
        write(d)
    guard()
    if d['phase']=='入口':issue(c,d,a,leg,guard,profile,pickup_data=data if pickup else None)
    if d['phase']==ISSUED:
        guard()
        verify(c,d,m,a,data,leg,profile)
    guard()
    ensure(d['phase']=='登台' and ct.point(d.get('landing')) and d.get('issued')
           and math.dist(d['landing'],leg['landing'][:2])<3,'登台数据不符')
    msg=gv.run(c,at,m,ticket,transfer=d,guard=guard,pickup=pickup)
    receipt=scout.result(m.id,ticket)
    if gv.complete(receipt) and receipt.get('ticket')==ticket and receipt.get('hook_source')==d['source']:
        guard()
        d.update(phase='已看到核心',observer=receipt['checksum'])
        write(d)
    return msg
