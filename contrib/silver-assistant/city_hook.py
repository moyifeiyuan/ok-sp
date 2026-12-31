"""Last-slot NPC street to a fixed hook, with independent visual handoff."""
import math
import atlas_store as st
import chest_hook as hook
import chest_run as ch
import city_entry as ce
import city_clearance
import city_travel as ct
import collection as co
import hook_map
import hook_scout
import hook_step
import street_yaw
from client import Stop
from growth import ensure

GATE='hook2228'
TARGET='SP2054'
KEY='2228'


def marker():
    return ct.digest([st.REV,ce.GATES[GATE],ce.ROOF_HASH,ce.city.OBSTACLE_HASH,city_clearance.HASH,hook_map._SHA,hook_map._GROUND_SHA,
                      hook_step._DIGEST,street_yaw.HASH,street_yaw.TARGETS[GATE],street_yaw.tolerance(GATE),KEY,TARGET])


def validate(d,streets,hooks):
    if 'hook_road' not in d:return
    road=d['hook_road']
    ensure(type(road) is dict and road.get('marker')==marker() and road.get('target')==TARGET
           and d.get('target')==TARGET and d.get('all_mode') is True and d.get('ids')==[]
           and d.get('safes') is False and d.get('hooks') is True and hooks is not False and streets is not False
           and d.get('phase')=='寻路' and not any(d.get(k) for k in ('street_leg','grid_leg','hook_watch','pending'))
           and type(d.get('goal')) is int and type(d.get('opened')) is list and not d.get('uncertain')
           and type(road.get('street_leg',{})) is dict and type(d.get('hook_leg',{})) is dict
           and ch.budget(d)==1,'钩索街道断点不符，需保留原有跨区与钩索选项')
    leg=d.get('hook_leg')
    if 'hook_leg' in d:
        ensure(leg.get('target')==TARGET and leg.get('setup')==KEY and leg.get('stage')=='issued'
               and (road.get('street_leg') or {}).get('phase')=='arrival','钩索转场与街道断点不符')


def bind(at,info):
    m=at.db.get(TARGET)
    done=st.progress()
    ensure(m and m.floor=='surface' and m.item=='chest_white' and not m.uncertain and not m.access
           and m.walkable and m.unlock_marker is False and m.z is not None and co.hold.permitted(at,m,info)
           and co.options(at,[m],done) and m.id not in co.load('开箱记录')
           and not (st.WORLD/'开箱凭据'/(TARGET+'.npz')).exists(),'街道钩索箱已处理或不符合收集条件')
    ensure(not any(q.id!=TARGET and q.kind=='宝箱' and q.floor==m.floor and m.dist(q.x,q.y)<24
                   for q in at.db.values()),'街道钩索箱附近出现其他箱子')
    pair=hook_step.maps(m).get(KEY)
    ensure(pair,'未找到同版钩索落脚面')
    return m,pair


def offer(at,f,d):
    road=d.get('hook_road')
    try:
        m,(leg,row)=bind(at,d.get('isolation'))
        ensure(TARGET not in d.get('skipped',{}) and TARGET not in d.get('opened',[]),'本批已处理')
        j=ce.Journey(at,GATE,road or {},marker())
        summary=j.preview(f)
        if not road:
            ensure(summary.get('yaw',{}).get('on_route') or
                   abs(street_yaw.error(getattr(f,'angle',-150),GATE))<=street_yaw.tolerance(GATE),
                   '路线不经过已核实的转向区域')
            street_yaw.clear(ch.paths.failed()+ce.city.panels())
        return dict(id=TARGET,setup=KEY,gate=list(j.goal),street=summary,landing=leg['landing'],
                    yaw=street_yaw.TARGETS[GATE],verified=False,inputs=0,
                    scope='最后一个名额尝试街道登台，实际挂钩与开箱都需要独立的画面核验。')
    except Stop:
        if road:raise
        return None


def preview(at,report,count):
    if not report.get('can_start'):return
    state=co.load(co.hold.NAME if report['isolation'] else '宝箱巡查')
    if state.get('phase') in co.hold.CLOSED:state={}
    if (count-len(state.get('opened',[]))!=1 or state.get('hook_leg') or state.get('street_leg') or
            state.get('hook_watch') or state.get('grid_leg')):return
    if not state.get('hook_road') and state.get('phase') in ('寻路','暂停','核对交互') and state.get('target'):return
    try:f=ce.previous()
    except Stop:return
    return offer(at,f,dict(state,isolation=report['isolation']))


def select(at,f,d):
    if d.get('hook_road'):
        validate(d,True,True)
        return bind(at,d.get('isolation'))[0]
    if (ch.budget(d)!=1 or d.get('street_leg') or d.get('grid_leg') or d.get('hook_leg')
            or d.get('hook_watch') or d.get('phase') in ('寻路','暂停','核对交互') and d.get('target')):return
    row=offer(at,f,d)
    if row:
        d['hook_road']=dict(target=TARGET,marker=marker())
        d['routes']=[row]
        return at.db[TARGET]


def follow(c,at,m,d):
    validate(d,True,True)
    co.hold.check_transfer(d,None)
    target,pair=bind(at,d.get('isolation'))
    ensure(m==target,'钩索箱已变化')
    hook.guard(at,m,d)
    road=d['hook_road']
    j=ce.Journey(at,GATE,road,marker())
    def guard():
        saved=co.load(co.hold.NAME if d.get('isolation') else '宝箱巡查')
        ensure(saved.get('ticket')==d['ticket'] and saved.get('target')==TARGET and saved.get('phase')=='寻路'
               and saved.get('hook_road')==road and saved.get('opened')==d['opened']
               and saved.get('isolation')==d.get('isolation') and not saved.get('pending')
               and not saved.get('hook_leg') and saved.get('hooks') is True
               and st.progress().get(TARGET) not in (*ch.FINAL,'受阻'),'街道钩索状态已变更')
    f=j.run(c,at,d['ticket'],guard,lambda:ch.checkpoint(d))
    guard()
    leg,row=pair
    others=[r for r in hook_map.index() if r[0]!=KEY and math.dist(r[2][:2],leg['aim'][:2])<70]
    ensure(math.dist(j.goal,(f.x,f.y))<=1.5 and abs(street_yaw.error(f.angle,GATE))<=street_yaw.tolerance(GATE)+1
           and hook_scout.corridor(leg['aim'],f,KEY,others),'钩索入口位置或朝向不符，未挂钩')
    hook.guard(at,m,d)
    landed=hook.transfer(c,at,m,d,{KEY:pair},f)
    ensure(landed is not None,'入口没有唯一的钩索提示，保留到达断点，未按 F')
    return landed
