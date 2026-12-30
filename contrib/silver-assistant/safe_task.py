"""Experimental four-wheel game puzzle. No cloud service or guessing."""
import re,time,json,math
from dataclasses import dataclass
from growth import ensure
from vision import exploring,words,Page
import atlas_store as store
import chest_run as ch
import point_import

def validate(m):
    from safe_clues import REVISION
    if (store.REV!=REVISION or m.item!='chest_safe' or not m.walkable
            or not re.fullmatch('[0-9]{4}',m.code or '')
            or point_import.load_clues().get(m.id)!=m.code):
        raise ValueError('仅支持与当前本机点位表匹配、有四位线索的地面游戏锁箱')

def paired(crop,zoom,*,opened=False):
    # This specific loft has three fixed interaction rows. Verify all three,
    # the F icon and both long gold borders. Never scroll or guess selection.
    from client import ROOT,np
    from vision import score
    page=Page(words(crop,(0,0,575,332),zoom))
    page.guard()
    rows=sorted(page.items,key=lambda w:w.y)
    if opened:
        labels=['开启宝箱','查看']
        boxes=[(207,117,.70),(187,192,.50)]
        selected=0
    else:
        labels=['开启宝箱','保险箱','查看']
        boxes=[(207,79,.70),(198,154,.70),(187,229,.60)]
        selected=1
    if [w.s for w in rows]!=labels:return
    if any(abs(w.x-x)>6 or abs(w.y-y)>3 or w.score<threshold for w,(x,y,threshold)
            in zip(rows,boxes)):return
    with np.load(ROOT/'chest_key.npz',allow_pickle=False) as t:
        if opened:
            y=rows[0].y
            if score(crop[y-20:y+20,147:277],t['label'])<.78:return
        for i,w in enumerate(rows):
            icon=score(crop[w.y-24:w.y+24,19:84],t['key'])
            if (i==selected and icon<.84) or (i!=selected and icon>.55):return
            for edge in (w.y-28,w.y+28):
                line=crop[edge-3:edge+4,112:316]
                mask=(line[:,:,2]>162)&(line[:,:,1]>132)&(line[:,:,0]<155)
                count=int((mask.sum(axis=1)>170).sum())
                if (i==selected and count<2) or (i!=selected and count):return
    w=rows[selected]
    return w.s,(w.x+895,w.y+410)

def prompt(a,m,zoom=1.6):
    if exploring(a) and m.item=='chest_safe':
        found=ch.key_prompt(a[410:742,895:1470],('保险箱','保险柜','打开保险箱','开启保险箱'),zoom,allow_distance=True)
        if not found and m.id=='SP3558' and m.dist(2305,648)<2:
            found=paired(a[410:742,895:1470],zoom)
        if found and tracked(a):return found

@dataclass(frozen=True)
class Reels:
    digits:str
    cursor:int

def read(a):
    import safe_reels
    if not exploring(a):
        result=safe_reels.inspect(a)
        if result:return Reels(*result)

def step(state,goal,sign):
    todo=[i for i in range(4) if state.digits[i]!=goal[i]]
    if not todo:return
    k=state.cursor
    if k not in todo:return 'A' if min(todo)<k else 'D'
    inc=(int(goal[k])-int(state.digits[k]))%10
    return 'W' if (inc<=5)==(sign>0) else 'S'

def after(state,key,sign):
    k=state.cursor
    if key in ('A','D'):return Reels(state.digits,k+(1 if key=='D' else -1))
    a=list(state.digits)
    a[k]=str((int(a[k])+(sign if key=='W' else -sign))%10)
    return Reels(''.join(a),k)

def winnings(a):
    from safe_reels import reward
    return reward(a)

def preserve(frames,ident,ticket):
    """Keep only the reel/award areas on this PC. The file never clears a pending operation."""
    import os,tempfile
    from client import np
    ensure(re.fullmatch(r'SP[0-9]{1,7}',ident),'无效锁箱编号')
    folder=store.WORLD/'开箱凭据'
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/(ident+'-锁箱.npz')
    cache=tempfile.NamedTemporaryFile(dir=folder,delete=False)
    try:
        with cache:
            np.savez_compressed(cache,ticket=ticket,target=ident,
                modal=np.stack([a[435:900,553:1411] for a in frames]),
                right=np.stack([a[263:808,1540:1917] for a in frames]),
                field=np.array([exploring(a) for a in frames],dtype=bool))
        os.replace(cache.name,dest)
    finally:
        if os.path.exists(cache.name):os.unlink(cache.name)

def verify(c,*,archive=None):
    # Finish the burst before starting OCR. A slow read used to hide the transition.
    frames=[]
    for _ in range(18):
        c.hold(.38)
        frames.append(c.grab())
    if archive:archive(frames)
    results=[]
    gap=False
    for a in frames:
        v=winnings(a)
        if v:
            if gap or (results and results[0]!=v):return None
            results.append(v)
        elif results:gap=True
    if results:return results[0] if len(results)>=2 else None
    return sidebar(frames)

def sidebar(frames):
    from oksp_receipt import cross_check
    checked=[]
    rows=[]
    seen={}
    previous=None
    found=None
    ended=False
    for a in frames:
        if exploring(a):
            values=ch.toast(a)
            checked.append(a)
            rows.append(values)
        else:values={}
        row={k:values[k] for k in ('晶体','盎司','声望') if k in values}
        if not row:
            if previous:ended=True
            previous=None
            continue
        if ended or any(type(n)!=int or n<=0 or seen.get(k,n)!=n for k,n in row.items()):return None
        seen.update(row)
        if previous==row and '晶体' in row and '盎司' in row:
            found=row
        previous=row
    if found and not cross_check(checked,rows)['conflict']:
        return found

def receipt(m,ticket,proof,*,source='多帧锁箱奖励回执'):
    log=store.WORLD/'开箱记录.json'
    old=json.loads(log.read_text('utf8')) if log.is_file() else {}
    ensure(store.progress().get(m.id) in ('操作待定','待核验'),'锁箱已处理或没有对应的交互')
    ensure(m.id not in old,'该锁箱已有奖励记录，保留原记录')
    store.write_json(log,{**old,m.id:{'证据':source,'ticket':ticket,'at':int(time.time()),**proof}})
    store.mark(m.id,'已确认')

def turn(c,goal,save,*,settle=False,archive=None):
    """Verify the effect of every single key, learning W/S orientation once."""
    if settle:
        # Wait out the opening animation. No dial input until two fresh
        # frames agree inside turn(), even if a partial frame appears here.
        for _ in range(7):
            if read(c.grab()) is not None:break
            c.hold(.32)
    previous=None
    sign=None
    for n in range(29):
        one=read(c.grab())
        c.hold(.16)
        two=read(c.grab())
        if two is None and previous and key in ('S','W') and (one is None or one.digits==goal):
            if any(after(previous,key,v).digits==goal for v in ((sign,) if sign else (1,-1))):
                return verify(c,archive=archive)
        ensure(one and one==two,'未识别到稳定的游戏转盘和选中位')
        if previous:
            if key in ('A','D'):
                ensure(one==after(previous,key,1),'切换后的选中位不符')
            else:
                directions=[v for v in ((sign,) if sign else (1,-1)) if after(previous,key,v)==one]
                ensure(len(directions)==1,'转盘变化与单次按键不符')
                sign=directions[0]
        key=step(one,goal,sign or 1)
        if key is None:
            ensure(previous is not None and previous.digits!=goal,'进场时已是目标数字，未确认关联')
            c.hold(.9)
            return verify(c,archive=archive)
        ensure(n<28,'转盘步数超限')
        save('转盘',step=n+1,observed=one.digits,cursor=one.cursor,key=key)
        ensure(read(c.grab())==one,'输入前游戏界面已改变')
        predicted=sign is not None and key in ('W','S') and after(one,key,sign).digits==goal
        c.tap(key,.08)
        # When orientation has already been measured, a final turn requires
        # fresh rewards. Never press again if the last key could have solved it.
        if predicted:return verify(c,archive=archive)
        previous=one
        c.hold(.5)

def entrance(m):
    """Separate entrances from ordinary 2D waypoints so that the upper layer
    cannot shortcut directly to the marker at the bottom of the spiral."""
    import math
    path=store.WORLD/'锁箱入口'/(m.id+'.json')
    if not path.exists():return []
    ensure(path.stat().st_size<4096,'入口文件过大')
    pts=json.loads(path.read_text('utf8'))
    ensure(type(pts)==list and 2<=len(pts)<=16,'入口路线无效')
    line=[]
    prev=m
    for p in pts:
        ensure(type(p)==list and len(p)==2 and all(type(t)==int for t in p)
            and 0<=p[0]<6144 and 0<=p[1]<4096 and m.dist(*p)<=135 and
            math.hypot(prev.x-p[0],prev.y-p[1])<=60,'入口途经点不符合范围')
        prev=ch.point(*p)
        line.append(prev)
    ensure(12<=line[-1].distance(m)<=22,'最后一个入口点应在锁箱附近')
    return line

def tracked(a):
    if not exploring(a):return False
    q=Page(words(a,(5,320,590,536),1.5))
    q.guard()
    return bool(q.find('觅闻锁箱') and q.any('解开保险箱的密码'))

def approach(c,at,m,ticket):
    f=ch.position(c,walk_only=True)
    if f.distance(m)<12 and prompt(c.grab(),m):return f
    if m.id=='SP3259':
        import felix_route
        return felix_route.approach(c,m,ticket)
    if m.id=='SP3558':
        import loft_task as loft
        if loft.profile().is_file():
            from dataclasses import replace
            state=loft.read()
            door=replace(m,x=2265,y=665)
            if (state.get('phase') not in ('上楼','升跃已到达','升跃待核验','翻窗待核验')
                 and f.distance(door)>16 and f.distance(ch.point(2311,633))>5
                 and not (f.distance(m)<29 and tracked(c.grab()))):
                ensure(f.distance(m)<=720 and f.distance(door)<=720,'锁箱或入口超出本段范围')
                route=dict(ticket=ticket,mode='puzzle',target=m.id,phase='前往楼梯',steps=0)
                try:f=ch.travel(c,door,f,route)
                except ch.Blocked as exc:raise ch.PuzzleBlocked(str(exc)) from exc
            f=loft.enter(c,m,f,ticket)
            ensure(f.distance(m)<29 and tracked(c.grab()),'未核实阁楼内锁箱任务')
    line=entrance(m)
    inside=bool(line and f.distance(m)<=64 and tracked(c.grab()))
    if not inside:
        ch.approach_puzzle(c,at,m,ticket,check_lock=False)
        f=ch.position(c,walk_only=True)
        if not line or f.distance(m)>7 or prompt(c.grab(),m):return f
        inside=tracked(c.grab())
    if not inside:
        d=dict(ticket=ticket,mode='puzzle',target=m.id,phase='绕行入口',steps=0)
        ch.checkpoint(d)
        f=ch.follow(c,m,f,d,line)
    elif f.distance(m)>22:
        # Rejoin only the portion after the tutorial triggered, in the basement.
        d=dict(ticket=ticket,mode='puzzle',target=m.id,phase='下层寻路',steps=0)
        suffix=line[-3:]
        idx=min(range(len(suffix)),key=lambda i:f.distance(suffix[i]))
        ensure(f.distance(suffix[idx])<24,'下层入口偏差过大')
        f=ch.follow(c,m,f,d,suffix[idx:])
    if f.distance(m)<12:return f
    ensure(12<=f.distance(m)<=24 and tracked(c.grab()),'未确认已进入锁箱下层，停止越障')
    from field_runner import ready
    from ash_flow import step_over
    ready(c)
    f=ch.position(c,f,walk_only=True)
    ensure(12<=f.distance(m)<=24 and tracked(c.grab()),'下层定位变化，停止越障')
    step_over(c,f.direction(m))
    return ch.position(c,f,walk_only=True)

def refine(c,m,f):
    # A surface marker can be offset from the actual prompt. Never make an
    # extra step based on distance alone or approach an untracked point.
    import indoor_lock
    from field_runner import ready
    if not 0<f.distance(m)<10 or prompt(c.grab(),m) or not tracked(c.grab()):return f
    ready(c)
    previous=None
    for i in range(3):
        d,spot=indoor_lock.observe(c)
        if not 1<=d<=5 or (previous is not None and d>=previous):return f
        here=ch.position(c,f,walk_only=True)
        ensure(here.distance(f)<3 and here.distance(m)<10,'接近前位置变化')
        if prompt(c.grab(),m):return here
        if i==2:return here
        ensure(store.progress().get(m.id) not in ch.FINAL,'锁箱状态变化')
        movement=indoor_lock.steering(d,spot)
        if here.distance(m)>=3.2:key=here.direction(m)
        elif movement:key=movement[0]
        else:return here
        a=c.grab()
        current=indoor_lock.marker(a)
        ensure(exploring(a) and current and math.dist(spot,current)<18,'靠近时标记变化')
        c.log(f'锁箱精确接近 {d} 米  {key}')
        c.walk(key,min(.38,max(.12,(d-1)*.137)))
        c.hold(.6)
        f=ch.position(c,here,walk_only=True)
        ensure(f.distance(here)<10 and f.distance(m)<12,'靠近时定位异常')
        if prompt(c.grab(),m):return f
        previous=d
    return f

def survey_arrival(c,m,f,*,allow_move=True):
    """Read-only lock check after navigation. Never start a dial or press F."""
    import indoor_lock
    def distance():
        readings=[]
        for zoom in (1.5,1.8,1.6):
            a=c.grab()
            ensure(exploring(a),'锁箱复核时已离开探索')
            d=indoor_lock.range_of(a,zoom)
            if d is not None:readings.append(d)
            if len(set(readings))>1:
                ensure(allow_move,'原地复核时距离读数冲突')
                return None
            c.hold(.12)
        return readings[0] if len(readings)>=2 else None

    meters=distance()
    if allow_move and meters is not None and 1<=meters<=5 and not prompt(c.grab(),m):
        f=refine(c,m,f)
        ensure(f.distance(m)<=7,'微调后偏离目标，未记录抵达')
        meters=distance()
    verified=False
    if meters is not None and meters<=4:
        verified=ch.opening(c,m,f,detect=prompt)
    g=ch.position(c,f,walk_only=True)
    ensure(g.distance(f)<2 and g.distance(m)<=7,'锁箱位置变化，未记录抵达')
    status=('距离未核实' if meters is None else '复核楼层' if meters>4 else
            '到附近' if verified else '交互未核实')
    return g,dict(map_pixels=round(g.distance(m),2),meters=meters,status=status,
                  prompt_verified=verified,interacted=False,solved=False)

def pending_reason():
    """Inspect the shared journal before a different lockbox can replace it."""
    path=store.WORLD/'锁箱任务.json'
    if not path.exists():return ''
    try:record=json.loads(path.read_text('utf-8-sig'))
    except (ValueError,OSError):return '锁箱记录无法读取，已保留原记录'
    if not isinstance(record,dict) or not isinstance(record.get('target'),str) or not record.get('phase'):
        return '锁箱记录格式异常，已保留原记录'
    key=record['target']
    status=store.progress().get(key)
    if (status in ('操作待定','待核验') or
            (record['phase'] in ('准备交互','转盘','待核验') and status!='已确认')):
        return '上次锁箱 '+key+' 尚待核验，未启动新的锁箱交互'
    return ''

def run(c,at,m,ticket,*,before=None):
    validate(m)
    reason=pending_reason()
    ensure(not reason,reason)
    ensure(store.progress().get(m.id) not in ch.FINAL,'锁箱已处理或交互尚未核验')
    report=dict(ticket=ticket,target=m.id)
    def save(phase,**fields):
        report.update(phase=phase,**fields)
        store.write_json(store.WORLD/'锁箱任务.json',report)
    save('寻路')
    try:
        from client import Stop
        import indoor_lock
        room=False
        wall=None
        digits=m.code
        if m.id=='SP2471':
            import wall_clue
            f,wall=wall_clue.survey(c,at,m,ticket,for_unlock=True)
            ensure(wall_clue.complete(wall,ticket),'墙面或返回位置未核实，未交互')
            digits=wall['clue']['digits']
            ensure(digits==m.code and 'resumed_from' not in wall,'本轮没有独立核实线索')
            save('已核实墙面',clue=wall['clue'])
        else:
            c.begin()
            try:
                f=approach(c,at,m,ticket)
            except Stop as exc:
                if str(exc)!=indoor_lock.NO_FIX or not indoor_lock.entry(m):raise
                indoor_lock.approach(c,m,save)
                room=True
                f=None
            if not room:f=refine(c,m,f)
    except Exception as exc:
        save('寻路中断',reason=str(exc))
        raise
    clear=ch.opening(c,m,f,detect=prompt,room=True) if room else f.distance(m)<12 and ch.opening(c,m,f,detect=prompt)
    if not clear:
        save('未发现唯一保险箱提示',last=None if room else [f.x,f.y])
        return m.id+' 平面附近没有核实到唯一的 F 保险箱提示，未交互'
    validate(m)
    ensure(store.progress().get(m.id) not in ch.FINAL,'锁箱进度已改变')
    if wall is not None:
        ensure(0<=time.time()-wall['clue']['observed_at']<=120,'墙面线索已过期，未开箱')
        now=ch.position(c,f,walk_only=True)
        live=c.grab()
        ensure(now.distance(f)<1.7 and now.distance(m)<7 and wall_clue._angle(now.angle,f.angle)<3
               and exploring(live) and tracked(live) and prompt(live,m),'箱前位置或交互已变化')
    save('准备交互')
    if before is not None:before()
    store.mark(m.id,'操作待定')
    try:
        c.tap('F')
        c.hold(1.65)
        proof=turn(c,digits,save,settle=True,archive=lambda frames:preserve(frames,m.id,ticket))
        ensure(proof,'未核实开锁后的奖励，暂停以免重复操作')
        receipt(m,ticket,proof)
        save('奖励已核验',receipt=proof,at=int(time.time()))
        return m.id+' 已核对转盘和奖励'
    except Exception as exc:
        if store.progress().get(m.id)=='已确认':raise
        store.mark(m.id,'待核验')
        save('待核验',reason=str(exc))
        raise
