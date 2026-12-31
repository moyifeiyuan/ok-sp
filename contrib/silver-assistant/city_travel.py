"""Opt-in, checkpointed NPC street travel. Never interacts with a grid or chest."""
import hashlib,json,math,re
import atlas_store as st
import city_routes as city
import city_pilot as pilot
import city_clearance as clearance
import city_traffic as traffic
import collection
import chest_run as ch
import grid_scout as scout
import grid_catch as catch
import field_runner
from client import Stop
from growth import ensure

MAX_STEPS=1350
MAX_DETOURS=3


def path(ident):
    ensure(type(ident) is str and re.fullmatch('[A-Z]{2}[0-9]{4}',ident),'跨区目标无效')
    p=st.WORLD/('跨区引导-'+ident+'.json')
    ensure(p.resolve()==p,'跨区记录路径无效')
    return p


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def number(v):
    return type(v) in (float,int) and abs(v)<1e7


def point(v):
    return type(v) is list and len(v)==2 and all(number(k) for k in v)


def walls(rows):
    ensure(type(rows) is list and len(rows)<=83,'受阻列表异常')
    clean=[]
    for row in rows:
        ensure(type(row) is dict and point([row.get('x'),row.get('y')]) and number(row.get('radius',11))
               and 0<row.get('radius',11)<=60,'受阻范围异常')
        clean.append(dict(x=row['x'],y=row['y'],radius=row.get('radius',11)))
    return clean


def signature(m,data):
    parts=[1,m.id,data['instance'],st.REV,scout._INDEX,city.DIGEST,city.ENTRY_HASH,city.gc.DIGEST]
    if clearance.installed():parts.extend([clearance.FULL_HASH,clearance.LINK_HASH])
    return digest(parts)


def read(m,data):
    p=path(m.id)
    if not p.exists():return {}
    ensure(p.is_file() and 0<p.stat().st_size<16384,'跨区记录异常')
    try:
        d=json.loads(p.read_text('utf8'))
        return validate_record(d,m,data)
    except (ValueError,TypeError,RecursionError) as e:
        raise Stop('跨区记录损坏，未移动') from e


def step_limit(data,leg=None):
    kind=data.get('gateway')
    # A late closure on the second hook approach can require a full lap.
    # The allowance is per leg. Further detours and restarts do not add more.
    if kind=='hook10120' and leg and leg.get('detours') and leg.get('walls') and leg.get('height') is not None:
        return 3600
    return {'hook2228':3600,'hook10120':2700}.get(kind,MAX_STEPS)


def validate_record(record,m,data):
    try:
        ensure(type(record) is dict,'跨区记录格式异常')
        d=record.copy()
        saved=d.pop('checksum',None)
        ensure(saved==digest(d) and d.get('signature')==signature(m,data),'跨区地图或记录已变更')
        ensure(point(d['origin']) and point(d['last']) and (d['height'] is None or number(d['height']))
               and d['phase'] in ('walk','detour','arrival') and number(d['cursor']) and d['cursor']>=0
               and number(d['speed']) and 12<=d['speed']<=19
               and type(d['steps']) is int and 0<=d['steps']<=step_limit(data,d)
               and type(d['stalls']) is int and 0<=d['stalls']<=3
               and type(d['detours']) is int and 0<=d['detours']<=MAX_DETOURS
               and number(d['seconds']) and 0<=d['seconds']<=.94
               and type(d['recent']) is list and len(d['recent'])<=10 and all(map(number,d['recent']))
               and walls(d['walls'])==d['walls'],'跨区记录参数异常')
        ensure(type(d.get('brake_steps',0)) is int and 0<=d.get('brake_steps',0)<=3,'跨区短步记录无效')
        if 'yaw' in d:
            import street_yaw
            ensure(data.get('gateway') in street_yaw.TARGETS,'非钩索街道出现转向记录')
            street_yaw.validate(d,data['gateway'])
        if 'strip_return' in d:
            ensure(data.get('street_box') and type(d['strip_return']) is int
                   and d['strip_return'] in (1,2) and d['seconds']==.31,'回正断点无效')
        traffic.validate(d)
        return d
    except (ValueError,KeyError,TypeError,OverflowError) as e:
        raise Stop('跨区记录损坏，未移动') from e


def save(m,d):
    st.write_json(path(m.id),dict(d,checksum=digest(d)))


def corridor(f,data):
    return min(scout._distance(f,q) for q in data['scout'])<=1.45


def plan(d,data):
    planner=city.plan
    if data.get('gateway'):
        import city_entry
        planner=city_entry.plan
    if data.get('street_box'):
        import city_chest
        planner=city_chest.plan
    line=planner(ch.point(*d['origin']),data,d['walls'],height=d['height'])
    if d.get('route') and d['height'] is not None and d['route']!=digest(line):
        # A saved full-street detour can predate local floor support.
        # Its complete digest must still match before we resume.
        previous=dict(local=False) if data.get('gateway') else dict(legacy=True)
        line=planner(ch.point(*d['origin']),data,d['walls'],height=d['height'],**previous)
    track=pilot.Track(line)
    if clearance.installed():
        track.clearance=clearance.load(full=True)
    elif data.get('gateway')=='hook2228':
        track.clearance=clearance.load()
    ensure(d['cursor']<=track.arc[-1] and (not d.get('route') or d['route']==digest(line)),
           '重建的街道与断点不符')
    track.cursor=d['cursor']
    return line,track


def first_settle(d,data,f):
    # First approach from the open street only. An existing observation of
    # crossing traffic or a departure from a prior box must stay pinned.
    if not d or not data.get('street_box') or data.get('source'):return False
    w=d.get('traffic_wait')
    if not w or w['rounds'] or w['seen'] or d['steps']!=1 or d['stalls']!=1:return False
    return (not d['detours'] and d['height'] is None and not d['seconds']
            and math.dist(d['origin'],w['at'])<.38
            and .75<=math.dist(w['at'],(f.x,f.y))<=5.25
            and math.dist(d['origin'],(f.x,f.y))<=5.25
            and (not f.count or abs((w['angle']-f.angle+180)%360-180)<1.2))


def verify_settle(c,f,d,guard):
    original=f
    for _ in range(2):
        guard()
        c.sleep(.24)
        f=fix(c,f)
        ensure(f.distance(original)<.45 and abs((d['traffic_wait']['angle']-f.angle+180)%360-180)<1.2,
               '首步后角色尚未站稳，保持原断点')
    guard()
    return f


def return_key(track,d,f,walls):
    # Only retrace a fresh lateral shove from a flat connector. Do not
    # broaden normal snapping or transfer to a nearby parallel street.
    import grid_lane as lane
    from copy import copy
    try:copy(track).locate(f)
    except Stop:pass
    else:return
    i=int(track.arc.searchsorted(d['cursor']))
    a,b=track.arc.searchsorted([d['cursor']-6,d['cursor']+6.])
    section=track.p[a:b]
    x,y=f.x,f.y
    prior=d.get('strip_return',0)
    ensure(prior in (0,1) and d['seconds']==(.31 if prior else .18)
           and not d['stalls'] and track.clearance is not None and i<len(track.arc)
           and len(section)>4 and (section[:,3]==3).all(),'偏离街道轨迹，需重新选路')
    anchor=track.p[i,:2]
    drift=math.dist(anchor,(x,y))
    last=math.dist(anchor,d['last'])
    delta=math.dist(d['last'],(x,y))
    low,high=section[:,2].min(),section[:,2].max()
    ensure(high-low<8 and 6.5<drift<=12.2 and delta<=7.32 and
           ((not prior and last<=4.6 and drift-last>=delta*.85) or
            (prior and drift<last-1.5 and last<=12.2)),'偏离位置不符合平路横移')
    near=track.clearance.near(x,y,low,high,14.)
    walls=walls+[w for w in track.fixtures if city.overlaps(w,low,high)]
    choices=[]
    for k,key in enumerate(scout.KEYS):
        u,v=lane.direction(f.angle+45*k)
        align=((anchor[0]-x)*u+(anchor[1]-y)*v)/drift
        if align<.92:continue
        end=(x+u*6.91,y+v*6.91)
        if city.blocked((x,y),end,walls,.5):continue
        if len(near) and not track.clearance.allows(near,(x,y),end,section):continue
        choices.append((align,key))
    ensure(choices,'回到原街道的路径受阻')
    return max(choices)[1]


def back_to_strip(c,track,d,f,guard,profile,walls,persist,m):
    key=return_key(track,d,f,walls)
    if key is None:
        d.pop('strip_return',None)
        return f
    ensure(not field_runner.ready(c),'回正前切换了角色，请重新定位')
    quiet=0
    for _ in range(8):
        guard()
        quiet=quiet+1 if traffic.sample(c)['state']=='quiet' else 0
        if quiet>=2:break
    ensure(quiet>=2,'街道仍有车流，未回正')
    g=fix(c,f)
    ensure(g.distance(f)<.45 and return_key(track,d,g,walls)==key,'回正前站位变化')
    guard()
    ensure(not catch.prism.visible(c.grab(),profile),'回正前持物状态变化')
    d.update(last=[g.x,g.y],steps=d['steps']+1,seconds=.31,brake_steps=3,
             strip_return=d.get('strip_return',0)+1)
    persist(m,d)
    c.log('车流静止，向原街道回正')
    c.walk(key,.31)
    c.sleep(.45)
    return fix(c,g)


def short_coast(d,data,f):
    return (data.get('street_box') and d['phase']=='walk' and d['seconds'] in (.06,.10)
            and 'traffic_wait' not in d
            and d['seconds']*24+3<math.dist(d['last'],(f.x,f.y))<=6.1)


def check_coast(track,d,f):
    # A short input can coast through several minimap updates. Only accept
    # this on continuous NPC pavement, never at a transfer or on stairs.
    before=track.cursor
    try:
        i,drift=track.locate(f)
        j=int(track.arc.searchsorted(before))
        ensure(drift<=4.6 and 0<=track.cursor-before<=6.5 and track.clearance is not None,
               '短按落点偏离街道')
        q=track.p[max(0,j-1):i+2]
        low,high=q[:,2].min(),q[:,2].max()
        ensure(not q[:,3].any() and high-low<=35,'短按落点接近换层或接驳')
        start,end=d['last'],[f.x,f.y]
        near=track.clearance.near(*start,low,high,7.)
        walls=city.panels()+d['walls']+[w for w in track.fixtures if city.overlaps(w,low,high)]
        ensure(not city.blocked(start,end,walls,margin=.48)
               and (not len(near) or track.clearance.allows(near,start,end,q)),'短按滑行段受阻')
    finally:
        track.cursor=before


def confirm_coast(c,track,d,f,guard,profile):
    original=f
    for _ in range(2):
        guard()
        c.sleep(.24)
        f=fix(c,f)
        ensure(f.distance(original)<.45 and abs((original.angle-f.angle+180)%360-180)<1.2
               and math.dist(d['last'],(f.x,f.y))<=6.1,'短按后尚未站稳')
    guard()
    ensure(not catch.prism.visible(c.grab(),profile),'短按后持物状态变化')
    check_coast(track,d,f)
    d['brake_steps']=3
    return f


def possible_push(d,data,f):
    if not data.get('street_box') or d['phase']!='walk' or d['seconds']!=.18:return False
    if d['stalls'] or len(d['recent'])<5 or d['recent'][-1]!=d['cursor']:return False
    return 7.32<math.dist(d['last'],(f.x,f.y))<=21. and d['cursor']-min(d['recent'])>=7.


def rewind(track,d,f):
    # Match a backwards slide to a recently walked straight segment only.
    import numpy as np
    warn='跨区中断后位置异常，禁止复用旧路线'
    a,b=track.arc.searchsorted([max(min(d['recent']),d['cursor']-22),d['cursor']])
    segment=track.p[a:b+1]
    ensure(len(segment)>5 and not segment[:,3].any() and np.ptp(segment[:,2])<6.,warn)
    dist=np.linalg.norm(segment[:,:2]-[f.x,f.y],axis=1)
    i=int(dist.argmin())
    new=float(track.arc[a+i])
    length=d['cursor']-new
    ensure(dist[i]<1.85 and 7<=length<=21.5 and
           min(abs(new-r) for r in d['recent'])<2.6 and
           math.dist(segment[-1,:2],d['last'])<2.6 and
           math.dist(segment[i,:2],segment[-1,:2])>=.98*length and
           abs(length-math.dist(d['last'],(f.x,f.y)))<2.,warn)
    track.cursor=new
    track.rewound=True
    return dict(d,last=[f.x,f.y],cursor=new,seconds=0.,recent=[],brake_steps=3)


def start(f,m,data,d):
    if d:
        if first_settle(d,data,f):
            # Validate the saved geometry before planning from the new fix.
            _,original=plan(d,data)
            idx,_=original.locate(f)
            ensure(original.p[idx,3]<4,'首步已离开街道')
            d=dict(d,origin=[f.x,f.y],last=[f.x,f.y],cursor=0.,recent=[],stalls=0,route=None,brake_steps=3)
            d.pop('traffic_wait')
            line,track=plan(d,data)
            ensure(abs(original.p[idx,2]-track.p[0,2])<=18,'首步出现楼层变化')
            d.update(route=digest(line))
            ensure(all(p in d['walls'] for p in walls(ch.paths.failed())),'新增受阻点，暂停')
            return d,line,track
        if data.get('gateway') in ('hook10120','hook2228') and d.get('yaw',{}).get('phase')=='turn':
            import street_yaw
            street_yaw.validate(d,data['gateway'])
            ensure(street_yaw.near(f)<=street_yaw.RADIUS,'离开街道校正区域')
        else:ensure(math.dist(d['last'],(f.x,f.y))<=d['seconds']*24+3 or short_coast(d,data,f) or possible_push(d,data,f),'跨区中断后位置异常，禁止复用旧路线')
        ensure(d['phase']!='arrival','已到观察走廊，当前位置变化，禁止重复跨区')
        ensure(all(p in d['walls'] for p in walls(ch.paths.failed())),'出现新的受阻记录，暂停原路线')
    else:
        d=dict(signature=signature(m,data),origin=[f.x,f.y],last=[f.x,f.y],height=None,steps=0,phase='walk',
               cursor=0.,seconds=0.,speed=16.,recent=[],stalls=0,detours=0,walls=walls(ch.paths.failed()))
    line,track=plan(d,data)
    if possible_push(d,data,f):d=rewind(track,d,f)
    if short_coast(d,data,f):check_coast(track,d,f)
    d.update(route=digest(line),phase='walk')
    return d,line,track


def collision_summary(track):
    field=track.clearance
    return dict(stride_check=field is not None,collision_shapes=len(field.planes) if field is not None else 0)


def preview(m,data):
    pos=collection.load('上次定位')
    ensure(point([pos.get('x'),pos.get('y')]),'缺少上次定位，先读取位置')
    f=ch.point(pos['x'],pos['y'])
    if corridor(f,data):return dict(phase='corridor',inputs=0,verified=False)
    d,line,track=start(f,m,data,read(m,data))
    track.locate(f)
    return dict(city.summary(line),**collision_summary(track),remaining=round(float(track.arc[-1])-track.cursor,2),steps=d['steps'],
                phase='resume' if d['steps'] else 'street',detours=d['detours'],source='上次定位')


def paired_fix(c,local,prior):
    # Compare both scales on the same video frame, then verify standstill.
    from ash_flow import locator
    last=None
    for _ in range(5):
        c.sleep(.12)
        image=c.grab()
        try:
            coarse=locator().fix(image)
            fine=local.fix(image)
        except Stop:
            last=None
            continue
        ensure(prior.distance(fine)<6.,'局部定位与街道地标不一致')
        if (coarse.distance(fine)<1.1 and abs((coarse.angle-fine.angle+180)%360-180)<1.5
                and abs(coarse.scale-fine.scale)<.018 and fine.count>=16 and 0<=fine.error<.8):
            if last and fine.distance(last)<.45 and abs((fine.angle-last.angle+180)%360-180)<1.2:
                return fine
            last=fine
        else:last=None
    raise Stop('局部定位与街道地标不一致')


def fix(c,old):
    f=ch.position(c,old,walk_only=True)
    if (7<=f.count and (f.count<16 or f.error>=.8) and 0<=f.error<1.5
            and 1.30<f.scale<1.44 and math.isfinite(f.angle) and point([f.x,f.y])):
        from ash_flow import near_map
        local=near_map(round(f.x/120)*120,round(f.y/120)*120)
        f=paired_fix(c,local,f)
    ensure(f.count>=16 and 0<=f.error<.8 and 1.30<f.scale<1.44 and math.isfinite(f.angle)
           and point([f.x,f.y]),'街道定位不可靠')
    return f


def reroute(m,d,f,track,*,persist=None):
    ensure(d['detours']<MAX_DETOURS,'绕行次数耗尽，暂停跨区')
    i=int(track.locate(f)[0])
    # A nearby street may belong to the floor below. Do not re-anchor a
    # stalled stair crossing or its handoff using just a projected position.
    nearby=track.p[max(0,i-1):i+2,3]
    ensure(not any(tag>=7 for tag in nearby),'楼梯受阻，保留原断点')
    ensure(not ((getattr(track,'trial_entry',False) and 4 in nearby) or
                (getattr(track,'trial_exit',False) and 6 in nearby)),
           '箱前试探受阻，保留原断点')
    ensure(not any(tag>=4 for tag in nearby),'局部接驳受阻，保留原断点')
    q=int(track.arc.searchsorted(track.cursor+12))
    ensure(q<len(track.arc),'入口附近受阻，未确认安全绕行')
    # Snapping to the nearest NPC vertex can first walk backwards over the
    # same street. An arc-length offset alone can put the obstacle on our feet.
    while q<len(track.arc) and track.arc[q]<=track.cursor+22:
        x,y=map(float,track.p[q,:2])
        if 11.5<=math.hypot(f.x-x,f.y-y)<=14.5:break
        q+=1
    else:raise Stop('当前弯道太窄，暂停绕行')
    d['walls'].append(dict(x=x,y=y,radius=8))
    d.update(detours=d['detours']+1,stalls=0,origin=[f.x,f.y],height=float(track.p[i,2]),cursor=0.,
             route=None,phase='detour',seconds=0.,last=[f.x,f.y],recent=[])
    (persist or save)(m,d)


def alternative(m,d,f,track,data):
    """Build a fully resumable replacement without mutating the active leg."""
    from copy import deepcopy,copy
    proposal=deepcopy(d)
    proposal.pop('traffic_wait',None)
    # locate() updates the progress cursor. Keep even that change private.
    reroute(m,proposal,f,copy(track),persist=lambda *_:None)
    return start(f,m,data,proposal)


def replace_route(m,d,f,track,data,persist,guard):
    try:
        proposed,line,pilot_track=alternative(m,d,f,track,data)
    except Stop:
        # Keep the settled original leg. There is no usable bypass yet.
        # A later invocation can recheck whether the crossing is clear.
        persist(m,d)
        raise
    if guard:guard()
    persist(m,proposed)
    return proposed,line,pilot_track


def prefer_wait(m,d,f,track,data):
    # Six observations already elapsed. Give a crossing more time when
    # bypassing it requires a substantial extra walk, or no route is known.
    try:_,_,other=alternative(m,d,f,track,data)
    except Stop:return True
    remaining=track.arc[-1]-track.cursor
    return bool(other.arc[-1]-remaining>160.)


def run(c,at,m,data,ticket):
    ensure(catch.check(at,m)==data and not catch.saved(m,data),'已有试抓或目标发生变化')
    profile=catch.prism.profile()
    catch.grip.references()
    c.begin()
    ensure(not catch.prism.visible(c.grab(),profile),'已在持物，禁止跨区')
    f=fix(c,None)
    if corridor(f,data):return
    ensure(field_runner.profile().is_file(),'跑图角色尚未标定')
    drive(c,at,m,data,ticket,f,profile)


def drive(c,at,m,data,ticket,f,profile,*,guard=None,journey=None):
    gateway=data.get('gateway')
    ensure(bool(gateway)==(journey is not None),'缺少跨区任务记录')
    if gateway:
        ensure(guard and not data.get('street_box'),'跨区任务上下文异常')
        guard()
    persist=journey.save if gateway else save
    box=data.get('street_box')
    if box:
        import city_chest
        ensure(box==m.id and guard,'街道目标无效')
    saved=journey.read() if gateway else read(m,data)
    if first_settle(saved,data,f):
        f=verify_settle(c,f,saved,guard)
        ensure(first_settle(saved,data,f) and not catch.prism.visible(c.grab(),profile),'首步后状态变化')
        c.log('已核实首步延迟位移，从新站位重新规划')
    d,line,track=start(f,m,data,saved)
    if getattr(track,'rewound',False) is True:
        for _ in range(2):
            guard()
            c.sleep(.35)
            g=fix(c,f)
            ensure(g.distance(f)<.45 and abs((g.angle-f.angle+180)%360-180)<1.2,'街道仍在推移，未继续')
        guard()
        ensure(not catch.prism.visible(c.grab(),profile),'回退后已持物')
        c.log('已核实沿最近平直街段后退，按当前位置重新跟路')
    d.update(ticket=ticket)
    switches=0
    while True:
        local=None if gateway else (city_chest.bind(track,data,d['walls']) if box else city.local(data,d['walls']))
        track.street_stride=bool(box)
        obstacles=city.panels()+d['walls']
        if gateway in ('hook10120','hook2228'):
            import street_yaw
            if d.get('yaw',{}).get('phase') in ('turn','failed'):
                f=street_yaw.execute(c,m,d,f,obstacles,profile,guard,persist,gateway)
            if 'yaw' in d:track.max_pulse=.18
        c.log(f"街道剩余约 {track.arc[-1]-track.cursor:.0f} 像素，已绕行 {d['detours']} 次")
        while True:
            ensure(d['steps']<step_limit(data,d),'超过跨区步数预算')
            if box and (d['seconds']==.18 or 'strip_return' in d):
                before=d['steps']
                f=back_to_strip(c,track,d,f,guard,profile,obstacles,persist,m)
                if d['steps']!=before:continue
            coast=short_coast(d,data,f)
            if coast:f=confirm_coast(c,track,d,f,guard,profile)
            track.locate(f)
            if d['seconds']:
                moved=math.dist(d['last'],(f.x,f.y))
                ensure(coast or moved<=24*d['seconds']+3,'街道位移异常')
                if d['seconds']>=.2 and moved>.6:
                    d['speed']=max(12.,min(19.,.67*d['speed']+.33*moved/d['seconds']))
                d['stalls']=d['stalls']+1 if moved<.38 else 0
                d['seconds']=0.
            d.update(last=[f.x,f.y],cursor=track.cursor)
            recent=d['recent']
            if d['stalls'] in (1,2):
                def check_wait():
                    if guard:guard()
                    ensure(at.db.get(m.id)==m and not catch.prism.visible(c.grab(),profile),
                           '等待期间目标或持物状态变化')
                f=traffic.wait(c,d,f,lambda:persist(m,d),lambda old:fix(c,old),check_wait,
                               lambda g:prefer_wait(m,d,g,track,data))
                track.locate(f)
                d['cursor']=track.cursor
            # A pending crossing after a completed wait requires an alternate.
            if 'traffic_wait' in d or d['stalls']>=3 or (len(recent)==10 and max(recent)-min(recent)<3):
                if guard:guard()
                d,line,track=replace_route(m,d,f,track,data,persist,guard)
                break
            if box and track.arc[-1]-track.cursor<=5.:
                chart=city_chest.bank()[box]
                if not chart.near(f):
                    g=city_chest.view.at_prompt(c,chart,m,f,track,d,profile,guard)
                    if g is not None:
                        persist(m,d)
                        return g
            track.brake_steps=d.get('brake_steps',0)
            try:action=track.step(f,obstacles,local,d['speed'])
            except pilot.NoStride:
                # Do not re-anchor at a different elevation during a local transfer.
                i=track.locate(f)[0]
                ensure(not any(t>=4 for t in track.p[max(0,i-1):i+2,3]),
                       '局部接驳遇到立体障碍，保留断点')
                if guard:guard()
                d,line,track=replace_route(m,d,f,track,data,persist,guard)
                break
            if action is None:
                g=fix(c,f)
                if gateway:
                    guard()
                    journey.arrived(f,g)
                elif box:
                    ensure(f.distance(g)<.85 and city_chest.bank()[box].near(g),'箱前站位未核实')
                else:
                    ensure(f.distance(g)<.85 and scout._distance(g,data['scout'][0])<=1.45,'观察走廊入口未站稳')
                d.update(phase='arrival',last=[g.x,g.y])
                persist(m,d)
                return g
            if box or gateway:guard()
            ensure((gateway or box or not catch.saved(m,data)) and at.db.get(m.id)==m and not catch.prism.visible(c.grab(),profile),
                   '目标变化或已经持物，禁止继续跨区')
            if field_runner.ready(c):
                switches+=1
                ensure(switches<=1,'反复切换跑图角色')
                f=fix(c,f)
                continue
            if gateway in ('hook10120','hook2228') and 'yaw' not in d:
                adjustment=street_yaw.begin(f,action[3],gateway)
                if adjustment:
                    d['yaw']=adjustment
                    f=street_yaw.execute(c,m,d,f,obstacles,profile,guard,persist,gateway)
                    track.max_pulse=.18
                    continue
            key,seconds,_,_=action
            d.update(steps=d['steps']+1,seconds=seconds,recent=(recent+[track.cursor])[-10:])
            persist(m,d)
            import atlas_motion
            previous=f
            if seconds>=.18:
                sample=atlas_motion.record(c,lambda:c.walk(key,seconds))
            else:
                c.walk(key,seconds)
                sample=None
            # A short tap can finish before the background minimap updates.
            if seconds<.18:c.sleep(.55 if box and seconds<=.10 else .30)
            f=fix(c,f)
            if f.distance(previous)<.38:
                c.sleep(.24)
                f=fix(c,f)
            observation=atlas_motion.feedback(sample,previous,f,key)
            if observation and observation['reversal']:
                d['brake_steps']=3
                persist(m,d)
                c.log(f"检测到沿行进方向回退约 {observation['return_cm']:.0f} 厘米，后续三步减速复核")
            elif d.get('brake_steps',0):
                d['brake_steps']-=1
