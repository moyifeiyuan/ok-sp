"""Bound electric-grid run. A delivery, a prompt and a reward are separate proofs."""
import math,re,time
import numpy as np
import atlas_store as st
import chest_run as ch
import collection
import grid_catch as catch
import grid_chain as chain
import grid_grip as grip
import grid_lane as lane
import grid_platform as platform
import grid_scout as scout
import grid_signal as signal
from client import Stop
from growth import ensure
from vision import Page,words,exploring,same_spot


def name(ident):
    ensure(type(ident) is str and re.fullmatch('[A-Z]{2}[0-9]{4}',ident),'电网编号无效')
    return '电网开箱-'+ident


def read(ident):
    path=st.WORLD/(name(ident)+'.json')
    if path.exists():
        ensure(path.resolve()==path and path.is_file() and 0<path.stat().st_size<8192,'开箱断点异常')
        row=collection.load(name(ident))
        ensure(row and row.get('grid')==ident and row.get('phase') in ('approach','pending','done'),
               '开箱断点格式异常')
        return row
    return {}


def write(d):
    st.write_json(st.WORLD/(name(d['grid'])+'.json'),d)


def available(box):
    path=st.WORLD/'开箱凭据'/(box.id+'.npz')
    ensure(path.resolve()==path and not path.exists() and box.id not in collection.load('开箱记录'),
           '目标已有开箱凭据或记录，禁止重试')


def validate(at,m):
    pair=chain.binding(at,m)
    ensure(pair,'电网与奖励箱没有唯一关联')
    box,data,link=pair
    ensure(data.get('scout') and platform.chart(data,box) is not None,'本机无对应箱台地形')
    ensure(not any(q.kind=='宝箱' and q.id!=box.id and q.floor==box.floor and q.dist(box.x,box.y)<11
                   for q in at.db.values()),'箱台附近有其他箱子，无法唯一确认')
    d=read(m.id)
    if d:
        last=d.get('last')
        action=d.get('action')
        ensure(isinstance(last,list) and len(last)==2
               and all(type(t) in (int,float) and math.isfinite(t) for t in last)
               and box.dist(*last)<19 and type(d.get('stalls')) is int and 0<=d['stalls']<=2,
               '开箱断点站位不匹配')
        ensure(action is None or (type(action) is list and len(action)==2 and action[0] in scout.KEYS
               and type(action[1]) in (float,int) and .04<=action[1]<=.15 and
               type(d.get('angle')) in (float,int) and math.isfinite(d['angle'])),'开箱移动记录异常')
        ensure(d.get('revision')==st.REV and d.get('index')==scout._INDEX and d.get('link')==link
               and d.get('instance')==data['instance'] and d.get('chest')==box.id
               and d.get('chart')==platform.DIGEST and d.get('source')
               and type(d.get('steps')) is int and 0<=d['steps']<=20,'电网开箱断点不匹配')
        if d['phase'] in ('pending','done'):
            ensure(type(d.get('issued')) is str and d['issued'] and not action,'缺少开箱任务编号')
            return pair,d
    catch.check(at,m)
    available(box)
    return pair,d


def preview(at,m,*,travel=False):
    (box,data,_),d=validate(at,m)
    review=d.get('phase') in ('pending','done')
    result=dict(task='GridRun',grid=m.id,chest=box.id,preview=True,inputs=0,verified=False,
                phase=d.get('phase','survey'),verify_only=review,
                approach=None if review else platform.preview(data,box,ch.paths.failed()),
                scope='只重读原回执，禁止重按' if review else
                      '从电网观察走廊或同一任务断点继续。仅在确认断电和免费提示后尝试一次开箱')

    if travel:
        import city_travel
        if d or catch.saved(m,data):
            result['street']=dict(phase='skip',inputs=0,verified=False)
        else:
            result['street']=city_travel.preview(m,data)
            result['scope']='试验跨区行走至电网观察走廊。到达后重新核对任务、持物、断电、免费开箱及奖励。'
    return result


def receipt(box,ticket):
    frames=ch.receipt_frames(box,ticket)
    ensure(len(frames)==len(ch.RECEIPT_TIMES),'本次开箱裁图不完整，保留待核验')
    # Identical reward strips cannot contribute multiple independent observations.
    unique=[]
    rows=[]
    for a in frames:
        strip=a[263:808,1540:1917]
        row=ch.toast(a)
        rows.append(row)
        if not any(np.array_equal(strip,frames[i][263:808,1540:1917]) for i in unique):
            unique.append(len(rows)-1)
    from oksp_receipt import cross_check
    evidence=ch.consistent(rows)
    ensure(evidence and ch.consistent([rows[i] for i in unique])==evidence
           and not cross_check(frames,rows)['conflict'],'奖励数量重复、冲突或来自不同批次')
    ensure(evidence and len(evidence)>=2 and not any(signal.prompt(frames[-1],z) for z in (1.6,2.3)),
           '缺少独立一致的奖励或仍有开箱提示，禁止重试')
    return evidence


def settle(at,m,pair,d,ticket):
    box=pair[0]
    ensure(d['phase'] in ('pending','done'),'没有对应开箱意图')
    key=d['issued']
    evidence=receipt(box,key)
    ensure(chain.binding(at,m)==pair and read(m.id)==d,'领取核验期间目标变化')
    old=collection.load('开箱记录')
    done=st.progress()
    ensure(done.get(box.id) in ch.FINAL and done.get(m.id) not in collection.PENDING,'进度与开箱意图不符')
    ensure((done.get(box.id)=='已确认')==(done.get(m.id)=='已确认'),'机关与宝箱进度存在冲突')
    if box.id in old:
        ensure(old[box.id].get('证据')=='双帧奖励回执' and ch.matches(old[box.id],key,evidence),
               '现有回执与本批次不符')
    else:
        ensure(d['phase']=='pending' and done.get(box.id) in collection.PENDING,'原回执已丢失')
        old[box.id]=dict(ticket=key,证据='双帧奖励回执',at=int(time.time()),**evidence)
        st.write_json(st.WORLD/'开箱记录.json',old)
    ensure(done==st.progress() and read(m.id)==d and old==collection.load('开箱记录'),'记录已变化')
    if done.get(m.id)!='已确认' or done.get(box.id)!='已确认':
        ensure(d['phase']=='pending' and done.get(box.id) in collection.PENDING,'进度被修改，停止恢复')
        done.update({m.id:'已确认',box.id:'已确认'})
        st.write_json(st.WORLD/'进度.json',done)
    d.update(ticket=ticket,phase='done',reward=evidence)
    write(d)
    return m.id+' 电网完成，'+box.id+' 奖励复核通过'


def complete(ident,ticket):
    d=read(ident)
    if not ticket or d.get('ticket')!=ticket or d.get('phase')!='done':return False
    box=d.get('chest')
    log=collection.load('开箱记录').get(box)
    states=st.progress()
    return bool(d.get('issued') and d.get('revision')==st.REV and d.get('index')==scout._INDEX
                and d.get('chart')==platform.DIGEST and states.get(ident)==states.get(box)=='已确认'
                and collection.reward(log) and log.get('ticket')==d['issued'] and log['证据']=='双帧奖励回执'
                and collection.reward(log)==d.get('reward'))


def observe(c,data,box):
    a=c.grab()
    c.hold(.2)
    b=c.grab()
    f,g=grip.fix(a),grip.fix(b)
    status=signal.inspect(a,b,f,g,data['points'],box)
    ensure(status in ('shield_absent','wrong_angle','unresolved','open_prompt'),'屏障、任务或界面状态异常')
    for frame in (a,b):
        page=Page(words(frame,(8,372,553,589),1.55))
        page.guard()
        ensure(not page.any('关闭故障电网','电激核心','按下重置','使用液银操控')
               and not any('电网' in w.s or '电激' in w.s for w in page.items),'电网任务仍在')
    return status,g,b


def ready(c,box,previous,f):
    # Repeat the positive UI and position checks after the on-disk reservation.
    fresh=c.grab()
    g=grip.fix(fresh)
    ensure(grip.stable(previous,fresh,f,g) and f.distance(g)<.5 and g.distance(box)<5
           and exploring(fresh) and not ch.icon_rows(fresh),'开箱前画面变化或存在旧奖励')
    q=Page(words(fresh,(0,0,1919,1039),1.0))
    q.guard()
    ensure(not q.any('确认','是否','消耗','支付','购买','花费','兑换','解锁','交谈','开启机关',
                     '领取','投掷','放下','钥匙','钩索','升跃','电网','重置','需要使用','调查','挑战'),
           '存在其他交互或费用提示')
    one,two=signal.prompt(previous,1.6),signal.prompt(fresh,2.3)
    ensure(one and two and one[0]==two[0] and math.dist(one[1],two[1])<=4,'开箱提示发生变化')
    x,y=two[1]
    last=c.grab()
    h=grip.fix(last)
    ensure(exploring(last) and grip.stable(fresh,last,g,h) and g.distance(h)<.45 and h.distance(box)<5
           and not ch.icon_rows(last) and same_spot(fresh,last,(x,y),47,13)
           and same_spot(fresh,last,(945,y),15,15),'按键前提示或箱前位置变化')


def run(c,at,m,ticket,*,travel=False,guard=None):
    ensure(type(travel) is bool,'跨区选项须为布尔值')
    pair,d=validate(at,m)
    box,data,link=pair
    if d.get('phase') in ('pending','done'):
        return settle(at,m,pair,d,ticket)
    if not d:
        if travel and not catch.saved(m,data):
            import city_travel
            city_travel.run(c,at,m,data,ticket)
            ensure(validate(at,m)==(pair,{}) and not catch.saved(m,data),'跨区后电网状态变化')
        if guard:guard('survey')
        scout.run(c,at,m,ticket,grip=True,carry=True,**({'guard':guard} if guard else {}))
        evidence=scout.record()
        ensure(scout.complete(evidence,m.id,ticket) and evidence.get('delivered') is True,
               '未复核屏障解除')
        d=dict(grid=m.id,chest=box.id,instance=data['instance'],link=link,revision=st.REV,
               chart=platform.DIGEST,index=scout._INDEX,phase='approach',source=evidence['source'],
               ticket=ticket,last=evidence['position'],steps=0,stalls=0,action=None)
        ensure(validate(at,m)==(pair,{}),'解除后目标变化')
        write(d)
    else:c.begin()
    while True:
        before=read(m.id)
        ensure(before==d,'开箱任务状态已变化')
        pin=catch.saved(m,data)
        delivery=(pin or {}).get('delivery') or {}
        ensure(pin and pin['source']==d['source'] and delivery.get('delivered') is True and
               delivery.get('chart')==lane.gc.DIGEST and delivery.get('steps',0)>0,'缺少同一核心的送达记录')
        status,f,frame=observe(c,data,box)
        here=[f.x,f.y]
        action=d.get('action')
        moved=math.dist(d['last'],here)
        ensure(moved<=(action[1]*21+.82 if action else 1.) and f.distance(box)<19,
               '断点与当前站位不符')
        if action:
            dx,dy=lane.direction(d['angle']+45*scout.KEYS.index(action[0]))
            u,v=f.x-d['last'][0],f.y-d['last'][1]
            ensure(abs(u*dy-v*dx)<1.1 and u*dx+v*dy>-.4,'开箱接近时出现异常位移')
            d['stalls']=d['stalls']+1 if moved<.26 else 0
        app=platform.Approach(data,box,ch.paths.failed())
        cell=lane.cell(app.a,*here)
        ensure(lane.inside(app.a,cell) and app.valid[cell],'不在已核验的箱前区域')
        ensure(validate(at,m)==(pair,before) and catch.saved(m,data)==pin,'电网关联或断点变化')
        d.update(last=here,angle=f.angle,ticket=ticket,action=None)
        if status=='open_prompt':
            ensure(f.distance(box)<5 and abs(32260+int(app.a.h[cell])/100-box.z)<48,
                   '宝箱高度或距离不符')
            ready(c,box,frame,f)
            available(box)
            ensure(catch.check(at,m)==data and read(m.id)==before and catch.saved(m,data)==pin,'开箱前状态变化')
            if guard:guard('reserve')
            d.update(phase='pending',issued=ticket)
            write(d)
            st.mark(box.id,'操作待定')
            ready(c,box,frame,f)
            ensure(read(m.id)==d and chain.binding(at,m)==pair and st.progress().get(box.id)=='操作待定'
                   and st.progress().get(m.id) not in ch.FINAL and catch.saved(m,data)==pin,
                   '已保留待核验，拒绝重复交互')
            available(box)
            if guard:guard('press')
            c.tap('F')
            ch.capture_receipt(c,box,ticket,exclusive=True)
            return settle(at,m,pair,d,ticket)
        ensure(d['steps']<20 and d['stalls']<2,'箱台受阻，未继续尝试')
        action=app.step(f,app.route(f))
        ensure(action,'未看到可确认的免费开箱提示')
        d.update(action=list(action),steps=d['steps']+1)
        write(d)
        fresh=c.grab()
        g=grip.fix(fresh)
        ensure(exploring(fresh) and grip.stable(frame,fresh,f,g) and f.distance(g)<.45,
               '开箱短步前定位或界面变化')
        dx,dy=lane.direction(g.angle+45*scout.KEYS.index(action[0]))
        ensure(lane.clear(app.a,app.valid,g.x,g.y,g.x+21*action[1]*dx,g.y+21*action[1]*dy,
                          step_ok=platform.lip) and read(m.id)==d,'箱前通路已变化')
        c.walk(*action)
        c.hold(.52)
