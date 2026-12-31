"""A single background river circuit. No menus, teleport, interaction or spending."""
import json,math
from client import Stop
from growth import ensure
from vision import exploring
import atlas_store as st
import chest_run as ch
import field_runner as runner
import recover_pin as pin
import wolf_hunt as hunt

STREET=((3855,454),(3815,454),(3780,453),(3745,450),(3710,446),(3670,438),(3640,429),(3620,421))
BANK=((3612,396),(3612,364),(3604,333),(3608,295),(3614,263),(3631,234),(3650,223),
      (3685,229),(3685,250),(3712,257),(3718,284),(3719,293),(3712,302),hunt.EAST)
INNER=((3712,306),(3680,328),(3652,307),(3648,289),(3642,276))
ROUTE=STREET+BANK+INNER
SPOTS=(len(STREET)+len(BANK)-1,len(ROUTE)-1)
FILE='河岸巡猎.json'
SETTLED=('verified','unclear','absent')
FIGHT=('wolf_fight','active','receipt')
PHASES=('go','home','pin','done')+SETTLED+FIGHT

def saved():
    path=st.WORLD/FILE
    if not path.exists():return {}
    try:
        data=json.loads(path.read_text('utf8'))
        ensure(isinstance(data,dict) and data.get('mode')=='river' and
               hunt.valid_ticket(data.get('ticket')) and hunt.valid_ticket(data.get('launch')) and
               data.get('phase') in PHASES and type(data.get('index')) is int and 0<=data['index']<len(ROUTE)
               and type(data.get('steps')) is int and 0<=data['steps']<=256,'河岸断点无效')
        if data['phase'] in FIGHT:ensure(data.get('engaged') is True,'战斗断点不完整')
        return data
    except (ValueError,TypeError,RecursionError) as e:raise Stop('河岸断点不可读') from e

def receipt_path(ticket):
    ensure(hunt.valid_ticket(ticket),'巡猎编号无效')
    p=st.WORLD/'巡猎记录'/(ticket+'.json')
    ensure(p.resolve()==p,'历史记录不能重定向')
    return p

def proof(ticket):
    path=receipt_path(ticket)
    if path.is_file():
        row=json.loads(path.read_text('utf8'))
        ensure(isinstance(row,dict) and row.get('ticket')==ticket and row.get('phase')=='done',
               '历史记录不匹配')
    else:row=saved()
    return row.get('evidence') if row.get('ticket')==ticket else None

def keep(data):
    # Retain the linkage after a new job replaces the latest checkpoint.
    for ident in {data['ticket'],data['launch']}:
        path=receipt_path(ident)
        if path.exists():
            ensure(json.loads(path.read_text('utf8'))==data,'记录已存在，未覆盖')
        else:st.write_json(path,data)

class Circuit(hunt.Job):
    def __init__(self,launch):
        ensure(hunt.valid_ticket(launch),'任务编号无效')
        self.file=st.WORLD/FILE
        old=saved()
        if old and old['phase']=='done':
            keep(old)
            if launch in (old['ticket'],old['launch']):
                self.data=old
                return
        ensure(not receipt_path(launch).exists(),'历史任务已归档，未再次出发')
        if old and old['phase']!='done':
            self.data=old
        else:
            self.data=dict(ticket=launch,launch=launch,phase='go',mode='river',target='river',
                           steps=0,index=0,engaged=False,reroutes=0)

def reliable(c,f):
    return ch.river_fix(c,f)

def nearest(f,indices):
    return min((f.distance(ch.point(*ROUTE[i])),i) for i in indices)

def enter(f):
    dist,i=nearest(f,range(len(STREET)))
    ensure(dist<=21,'请先接近莫戈街图钉或西侧实测直街')
    return i

def site(d):
    xy=d.get('last')
    if not isinstance(xy,list) or len(xy)!=2 or not all(type(k) in (int,float) and math.isfinite(k) for k in xy):
        return False
    return d['index']>=len(STREET)+6 and min(math.dist(xy,ROUTE[i]) for i in SPOTS)<=49

def end_walk(c,j,f):
    d=j.data
    if d['index']==0 and f.distance(ch.point(*pin.END))<10 and pin.on_street(f):
        j.move('pin','到达图钉附近，核验跑图角色',last=[f.x,f.y])
        return True
    return False

def bench_lane(d,f):
    # A bench occupies the inside of the bend. The outside lane was walked in both directions.
    if d['index']!=14 or not (3637<=f.x<=3659 and 219<=f.y<=235):return False
    trail=d.get('trail',[])
    return len(trail)>=3 and all(math.dist(p,[f.x,f.y])<2.6 for p in trail[-3:])

def pass_bench(c,j,f):
    d=j.data
    key=d['phase']
    ensure(d['index']==14,'不在长椅路段')
    ensure(d.get('bench_done')!=key,'本程已尝试过长椅绕行')
    start=d.get('bench_from')
    if start is None:
        ensure(bench_lane(d,f),'未核实长椅受阻')
        start=round(f.x)
        j.move(key,'长椅前停滞，转到外侧步道',bench_from=start,trail=[],leg=None,
               reroutes=d.get('reroutes',0)+1)
    ensure(3637<=start<=3659 and 217<=f.y<=236 and abs(f.x-start)<15,'偏离长椅绕行区')
    q=hunt.ash.world_point(start,221)
    if f.distance(q)>3.5:
        f=reliable(c,ch.follow(c,q,f,d,[q],precise=True))
    ensure(f.distance(q)<=3.5,'未核实已经绕到长椅外侧')
    j.move(key,'从外侧步道继续',bench_done=key,bench_from=None,leg=None,trail=[],last=[f.x,f.y])
    return f

def wait_on_street(c,j,q):
    # Traffic can temporarily push the walker away from the junction.
    # Do not treat standing still as proof that the route is clear.
    d=j.data
    i=d['index']
    key=[d['phase'],i]
    previous=d.get('waited',[])
    ensure(0<i<len(STREET) and (q.x,q.y)==STREET[i] and key not in previous
           and len(previous)<2,'此路段已等待过或不属于实测直街')
    f=reliable(c,ch.position(c,walk_only=True))
    ensure(f.count>=18 and f.error<=.8 and f.distance(q)<19 and
           math.dist(d['last'],[f.x,f.y])<4,'受阻后偏离直街，保留断点')
    j.move(d['phase'],'街口受阻，原地等候一次',waited=previous+[key],last=[f.x,f.y])
    c.hold(2.6)
    g=reliable(c,ch.position(c,f,walk_only=True))
    ensure(g.count>=18 and g.error<=.8 and g.distance(f)<2.5,'路口仍在移动，未恢复行走')
    j.move(d['phase'],'重新确认街口位置',last=[g.x,g.y],leg=None,trail=[])
    return g

def segment(c,j,f,q,spot):
    d=j.data
    if d.get('bench_from') is not None or bench_lane(d,f):
        f=pass_bench(c,j,f)
    i=d['index']
    nxt=i-1 if d['phase']=='home' else i+1
    street=STREET[nxt] if 0<i<len(STREET) and 0<=nxt<len(STREET) else None
    try:return reliable(c,ch.follow(c,q,f,d,[q],precise=spot,next_street=street))
    except (ch.Collision,ch.Blocked):
        if 0<i<len(STREET) and not spot:
            f=wait_on_street(c,j,q)
            return reliable(c,ch.follow(c,q,f,d,[q],next_street=street))
        if d['index']!=14 or d.get('bench_done')==d['phase']:raise
        f=reliable(c,ch.position(c,walk_only=True))
        if not bench_lane(d,f):raise
        f=pass_bench(c,j,f)
        return reliable(c,ch.follow(c,q,f,d,[q],precise=spot))

def walk(c,j):
    d=j.data
    home=d['phase']=='home'
    f=reliable(c,ch.position(c,walk_only=True))
    if 'last' not in d:
        ensure(not home,'缺少返程位置')
        d.update(index=enter(f),last=[f.x,f.y])
    ensure(math.dist(d['last'],(f.x,f.y))<29,'不在上次巡猎位置，未继续')
    while True:
        if home and end_walk(c,j,f):return
        i=d['index']
        q=hunt.ash.world_point(*ROUTE[i])
        ensure(f.distance(q)<56,'偏离河岸路段')
        ensure(d['steps']<240,'本轮河岸巡猎已达步数上限')
        spot=not home and i in SPOTS
        if d.get('leg')!=[q.x,q.y] and not bench_lane(d,f):d.update(leg=None,trail=[],target_reroutes=0)
        j.move(d['phase'],'返程' if home else '沿河寻怪',last=[f.x,f.y],waypoint=[q.x,q.y])
        if d.get('bench_from') is not None or f.distance(q)>(3.5 if spot else 5.6):
            try:f=segment(c,j,f,q,spot)
            except (ch.Collision,ch.Blocked) as e:raise Stop('街段持续受阻，保留当前位置') from e
        if spot:
            c.hold(1.65)
            f=reliable(c,ch.position(c,f,walk_only=True))
            ensure(f.distance(q)<7,'接近狼群时位置改变')
        if home and i==0:
            ensure(end_walk(c,j,f),'未能回到图钉街段')
            return
        if not home and i==len(ROUTE)-1:
            j.move('absent','两处均未核实战斗，原路返回',last=[f.x,f.y])
            return
        d.update(index=i-1 if home else i+1,last=[f.x,f.y])
        ch.checkpoint(d)

def battle(c,j):
    d=j.data
    ensure(d['phase']=='go' and not d.get('engaged') and site(d),'不在本次巡猎区域或已接战过一次')
    for _ in range(2):
        a=c.grab()
        ensure(not exploring(a) and ch.hud(a),'未核实河岸交战画面')
        c.hold(.09)
    j.move('wolf_fight','已预留唯一一场战斗',engaged=True,origin=list(d['last']))
    hunt.combat(c,j)

def retreat(c,j):
    d=j.data
    f=reliable(c,ch.position(c,walk_only=True))
    ensure(math.dist(d['last'],[f.x,f.y])<54,'战后位置异常')
    outcome=d['phase']
    ensure(outcome in SETTLED,'尚未核实战斗结束')
    dist,i=nearest(f,range(max(0,d['index']-3),d['index']+1))
    ensure(dist<44,'战后未匹配河岸路段')
    j.move('home','返回图钉',result=outcome,index=i,turn=[f.x,f.y],last=[f.x,f.y],
           out_steps=d['steps'],trail=[],leg=None)

def status(launch,exc=None):
    d=saved()
    if d.get('launch')!=launch:return '停止' if exc else '目标未达'
    if d['phase'] in FIGHT or d.get('result')=='unclear' or d['phase']=='unclear':return '待核验'
    if exc:return '停止'
    if d['phase']=='done' and d.get('result')=='verified' and d.get('drops') and d.get('pin_verified') is True:
        return '结束'
    return '目标未达'

def approach_job(at,d,f):
    from city_entry import Journey,RIVER
    if 'street_leg' not in d and nearest(f,range(len(STREET)))[0]<=21:return None
    return Journey(at,RIVER,d,[d.get('ticket'),STREET,pin.END])


def street_preview(at,old):
    from city_entry import previous
    pin.validate(at)
    if old.get('phase')=='done':old={}
    if 'street_leg' in old and (old.get('phase')!='go' or old.get('engaged') or 'last' in old):
        raise Stop('河岸跨区断点与本轮状态不符')
    if 'last' in old or old.get('phase','go')!='go':
        return dict(phase='circuit',inputs=0,verified=False)
    f=previous()
    journey=approach_job(at,old,f)
    return journey.preview(f) if journey else dict(phase='local',inputs=0,verified=False)


def approach_river(c,at,j,launch,f):
    d=j.data
    journey=approach_job(at,d,f)
    if not journey:return f
    def guard():
        pin.validate(at)
        ensure(d['phase']=='go' and not d.get('engaged') and 'last' not in d
               and d['steps']==0 and d['index']==0,'河岸路线已经启动，未重新出发')
    def persist():
        j.move('go','沿街道前往河岸巡猎起点',launch=launch)
    g=journey.run(c,at,launch,guard,persist)
    ensure(enter(g)==0 and exploring(c.grab()),'未到达河岸巡猎起点')
    journey.finish()
    return g


def run(c,at,launch,*,travel=False):
    pin.validate(at)
    ensure(runner.profile().is_file(),'缺少本机跑图角色标定')
    j=Circuit(launch)
    d=j.data
    if 'street_leg' in d:
        ensure(travel is True and d['phase']=='go' and not d.get('engaged') and 'last' not in d,
               '河岸跨区断点需按原选项续跑')
    if d['phase']=='done':return d['note']
    c.begin()
    if d['phase'] in FIGHT:
        j.move(d['phase'],d.get('note','复核原战斗'),launch=launch)
        if d['phase']=='receipt' and d.get('evidence'):
            drops,n=hunt.review(d['ticket'],d['evidence'])
            ensure(n>0,'上次战斗凭据不完整，未再出击')
            hunt.finish(j,drops)
        else:
            # Never issue another attack on a relaunched or interrupted engagement.
            ensure(exploring(c.grab()) and exploring(c.grab()),'上次战斗未确认结束，不重复接战')
            hunt.finish(j,{})
    if d['phase']=='go':
        ensure(not d['engaged'],'本次已经预留过交战')
        if 'last' not in d:
            f=reliable(c,ch.position(c,walk_only=True))
            if travel:f=approach_river(c,at,j,launch,f)
            j.move('go','从河岸街段开始',index=enter(f),last=[f.x,f.y],launch=launch)
        else:
            ensure(exploring(c.grab()),'续跑前必须先重新确认在探索画面')
            j.move('go','重新定位河岸路线',launch=launch)
        ensure(exploring(c.grab()),'必须先从探索界面开始')
        try:walk(c,j)
        except ch.Encounter:battle(c,j)
    if d['phase'] in SETTLED:retreat(c,j)
    if d['phase']=='home':
        j.move('home','继续返程',launch=launch)
        walk(c,j)
    ensure(d['phase']=='pin','返程尚未结束')
    j.move('pin','检查图钉下的一、二号位',launch=launch)
    pin.run(c,at,launch)
    rec=json.loads((st.WORLD/'图钉恢复.json').read_text('utf8'))
    ensure(rec.get('ticket')==launch and rec.get('stage')=='可用','图钉记录不匹配')
    msg={'absent':'两处均未确认敌人','unclear':'战斗结束，材料待核验','verified':'已核实材料'}[d['result']]
    if d.get('drops'):msg+=' '+ '、'.join(f'{k}×{v}' for k,v in d['drops'].items())
    j.move('done',msg+'，已回到图钉',pin_verified=True,last=rec['at'],recovered=rec['recovered'])
    keep(d)
    return d['note']
