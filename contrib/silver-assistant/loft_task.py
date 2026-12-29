"""One local loft. Do not transfer the height, switch or jump to other points."""
import json,math,time
from client import Stop,cv2,np
from growth import ensure
from vision import Page,words,score,exploring,same_spot
import atlas_store as store
from field_runner import ready

STEPS=((2272,667),(2278,665),(2276,654),(2275,652),(2271,646),
       (2271,643),(2282,642),(2295,638),(2304,638),(2312,633))
BACK=((2317,635),(2306,638),(2294,640),(2282,642),(2271,643),(2276,654),(2278,665),(2265,665))
def profile():
    return store.WORLD/'阁楼升跃.npz'

def adjusted(f,p,misses):
    if not misses:return f.direction(p)
    # On a narrow staircase the closest 45-degree heading can press against
    # the railing. Try an adjacent direction, then the opposite correction.
    keys=['D','SD','S','SA','A','WA','W','WD']
    base=keys.index(f.direction(p))
    angle=math.atan2(p.y-f.y,p.x-f.x)-math.radians(f.angle)-base*math.pi/4
    sign=1 if math.sin(angle)>0 else -1
    return keys[(base+(sign if misses==1 else -sign))%8]

def walk(c,f,line,save,*,allow_rail=False):
    from chest_run import position,point,step_over
    ensure(f.distance(point(*line[0]))<29,'起点偏离阁楼路线')
    count=0
    for i,xy in enumerate(line):
        p=point(*xy)
        misses=0
        for _ in range(9):
            d=f.distance(p)
            if d<=2.75:break
            ensure(count<48 and d<24 and misses<3,'阁楼楼梯受阻或偏离')
            if ready(c):
                f=position(c,f,walk_only=True)
                continue
            k=adjusted(f,p,misses)
            save(waypoint=i,last=[f.x,f.y],steps=count)
            if allow_rail and i==1 and misses==1 and d>9:step_over(c,k)
            else:c.walk(k,min(.32 if misses else .52,max(.084,(d-1)/17)))
            before=f
            f=position(c,f,walk_only=True)
            ensure(f.distance(before)<=21,'楼梯定位跳变')
            count+=1
            misses=misses+1 if f.distance(p)>d-.55 else 0
        else:raise Stop('楼梯未通过，不重复尝试')
    return f

def device(a,key,z):
    if not exploring(a):return False
    page=Page(words(a,(0,0,1919,1039),1.))
    page.guard()
    if page.any('支付','消耗','确认','兑换','购买','对话','打开','领取','选择','交谈','保险箱','查看','拾取'):return False
    labels=words(a,(1144,419,1300,485),z)
    return bool(len(labels)==1 and labels[0].s=='升跃装置' and labels[0].score>.73 and
                abs(labels[0].x-1190)<=3 and abs(labels[0].y-455)<=3 and score(a[431:479,1118:1154],key)>.90)

def path():
    return store.WORLD/'阁楼进度.json'

def read():
    return json.loads(path().read_text('utf8')) if path().is_file() else {}

def enter(c,m,f,ticket):
    from chest_run import position,point,step_over
    from safe_task import tracked,validate
    validate(m)
    ensure(m.id=='SP3558' and m.dist(2305,648)<2,'缺少此处升跃标定')
    state=read()
    if state.get('phase') in ('升跃待核验','翻窗待核验'):
        raise Stop('上次升跃或翻窗结果未核验，禁止再次操作')
    if tracked(c.grab()) and f.distance(m)<29:return f
    ensure(profile().is_file(),'没有本机升跃标定')
    with np.load(profile(),allow_pickle=False) as z:key=z['key']
    ensure(key.shape==(28,23,3) and key.dtype==np.uint8 and key.std()>8,'升跃图标参照异常')
    def save(**kw):
        state.update(ticket=ticket,at=time.time(),**kw)
        store.write_json(path(),state)
    def permissible():
        ensure(store.progress().get(m.id) not in ('操作待定','待核验','已确认'),'已尝试锁箱或等待核验')
    permissible()
    if state.get('phase')!='升跃已到达':
        if f.distance(point(2311,633))>5:
            line=STEPS
            if (state.get('phase')=='上楼' and 0<=time.time()-state.get('at',0)<600
                and math.dist(state['last'],(f.x,f.y))<10):
                line=STEPS[state['waypoint']:]
            offset=len(STEPS)-len(line)
            def save_step(waypoint,**kw):save(phase='上楼',waypoint=waypoint+offset,**kw)
            f=walk(c,f,line,save_step)
        for z in (1.8,2.4):
            f=position(c,f,walk_only=True)
            ensure(f.distance(point(2311,633))<5,'未到装置')
            a=c.grab()
            ensure(device(a,key,z),'未确认唯一升跃装置')
        permissible()
        ensure(same_spot(a,c.grab(),(1170,455),60,14),'升跃提示已变化')
        save(phase='升跃待核验')
        c.tap('F')
        c.hold(3.8)
        f=position(c,f,walk_only=True)
        ensure(f.distance(point(2322,634))<4.5 and not device(c.grab(),key,1.8),'未到升跃落点')
        save(phase='升跃已到达')
    ensure(f.distance(point(2322,634))<5 and 0<=time.time()-state.get('at',0)<90,'不在原升跃落点')
    ready(c)
    f=position(c,f,walk_only=True)
    goal=point(2325,646)
    c.walk(f.direction(goal),.68)
    c.hold(.73)
    f=position(c,f,walk_only=True)
    ensure(f.distance(point(2322,637))<4,'没有到达窗台')
    permissible()
    save(phase='翻窗待核验')
    step_over(c,f.direction(goal))
    c.hold(.73)
    f=position(c,f,walk_only=True)
    ensure(f.distance(goal)<6 and tracked(c.grab()),'翻窗后未核对到锁箱任务')
    save(phase='已入阁楼')
    return f

def leave(c,f,ticket):
    from chest_run import position,point,step_over
    state=read()
    ensure(state.get('ticket')==ticket and state.get('phase')=='已入阁楼' and
        store.progress().get('SP3558')=='已确认','不是本轮已确认阁楼锁箱')
    def save(**kw):
        state.update(kw)
        store.write_json(path(),state)
    f=walk(c,f,((2315,646),(2325,646),(2323,640)),save)
    ensure(f.distance(point(2323,640))<3.2,'未到返程窗口')
    save(phase='返程翻窗待核验')
    step_over(c,f.direction(point(2321,631)))
    c.hold(.95)
    f=position(c,f,walk_only=True)
    ensure(f.distance(point(2323,632))<4,'未回到窗外')
    save(phase='下楼')
    f=walk(c,f,BACK,save,allow_rail=True)
    save(phase='已返回街道')
    return f
