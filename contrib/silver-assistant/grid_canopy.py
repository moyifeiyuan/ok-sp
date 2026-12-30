"""SP2283 upper walkway to the western parasol. No interaction or grip."""
import numpy as np
from background import held_keys
from growth import ensure
from vision import exploring
import atlas_store as st
import chest_run as ch
import grid_lift as lift
import grid_core as core
import field_camera as cam
import field_runner

FILE='教堂西台'
TARGET=lift.TARGET
NODES=((5004.36,614.5,90),(5005,596,79),(4981,594,66),(4963,594,61),
       (4947,595,53),(4947,612,59),(4942.55,622.2,115),(4942.75,625.3,117))


def references():
    path=st.WORLD/(FILE+'.npz')
    ensure(path.is_file() and path.resolve()==path and path.stat().st_size<3700000,'缺少西侧露台标定')
    with np.load(path,allow_pickle=False) as src:views=src['views']
    ensure(views.shape==(9,420,927) and views.dtype==np.uint8 and all(t.std()>12 for t in views),
           '西侧露台标定无效')
    return views


def goal(i):return ch.point(*NODES[i][:2])


def near(f,i):
    if i==8:
        return (lift.valid_fix(f) and 4939<f.x<4949 and 615<f.y<620.4
                and abs(cam.error(f.angle,117))<6)
    return (lift.valid_fix(f) and f.distance(goal(i))<(2.4,5,5,5,5,5,1.73,2.3)[i]
            and abs(cam.error(f.angle,NODES[i][2]))<(4,13,16,17,17,24,5,6)[i])


def check(c,f,views,i):
    ensure(near(f,i),f'西台第 {i} 处位置或朝向不符')
    # A sideways view of the facade shifts horizontally with camera yaw.
    # The vertical bound stays tight so the lower courtyard cannot pass.
    center=(951-17*cam.error(f.angle,117 if i==8 else NODES[i][2]),250)
    prev=None
    for _ in range(2):
        a=c.grab()
        ensure(exploring(a) and core.landmark(a,views[i],center,180 if i<6 else 139,reprojection=9 if 1<=i<=5 else 7),
               f'未核实西台第 {i} 处所在楼层')
        if prev is not None:ensure(not np.array_equal(a[:950],prev[:950]),'西台画面未刷新')
        prev=a
        c.hold(.12)
    g=ch.position(c,f,walk_only=True)
    ensure(near(g,i) and g.distance(f)<1.6 and abs(cam.error(g.angle,f.angle))<2,'检查西台时位置变化')
    return g


def approach(c,f,i,save):
    q=goal(i)
    for _ in range(6):
        d=f.distance(q)
        if d<=3.5:break
        ensure(lift.valid_fix(f) and 4939<f.x<5011 and 586<f.y<619 and d<31,'超出桥面走廊')
        save('沿桥走向西台',f,next_node=i)
        c.walk(f.direction(q),min(.94,max(.105,(d-1.6)/15)))
        g=ch.position(c,f,walk_only=True)
        ensure(lift.valid_fix(g) and g.distance(f)<20 and g.distance(q)<d-.55,'桥面受阻或定位跳变')
        f=g
    c.hold(.46)
    return ch.position(c,f,walk_only=True)


def terrace(p):return 4935<p.x<4965 and 587<p.y<624


def record():
    import collection
    return collection.load(FILE)


def complete(d,ticket):
    return bool(ticket and d.get('ticket')==ticket and d.get('target')==TARGET
                and d.get('phase')=='已站上伞面' and d.get('node')==7 and d.get('frames')==2
                and d.get('solved') is False and d.get('collected') is False)


def run(c,at,ticket):
    m=at.db.get(TARGET)
    lift.permitted(m)
    last=record()
    views=references()
    cam.observer()
    ensure(field_runner.profile().is_file(),'缺少跑图角色标定')
    c.begin()
    f=ch.position(c,walk_only=True)
    starts=[i for i in range(9) if near(f,i)]
    if starts==[6,7]:
        starts=[min(starts,key=lambda j:f.distance(goal(j)))]
    ensure(len(starts)==1,'请从升跃落点或已标定的西台检查点开始')
    i=starts[0]
    ensure(not field_runner.ready(c),'跑图角色已变化，请重新观察')
    f=check(c,f,views,i)
    lift_id=lift.record().get('ticket')
    if i!=7 and last.get('phase')=='上伞待核验':
        ensure(i==0 and lift_id and lift_id!=last.get('lift_ticket') and ticket!=last.get('ticket'),
               '上次跳跃尚未核验，未重复按键')
    d=dict(ticket=ticket,target=TARGET,start=[f.x,f.y],start_node=i,node=i,lift_ticket=lift_id,
           solved=False,collected=False)
    def save(phase,f,**kw):
        d.update(phase=phase,last=[f.x,f.y],angle=f.angle,**kw)
        st.write_json(st.WORLD/(FILE+'.json'),d)
        c.log(f'{phase}  {f.x}, {f.y}  朝向 {f.angle}')
    while i<5:
        i+=1
        f=approach(c,f,i,save)
        f=check(c,f,views,i)
        save('桥面已核实',f,node=i,next_node=i+1)
    if i==5:
        save('转向花坛',f,next_node=6)
        f=cam.turn(c,ch.point(4948,609),116,terrace,tol=3,limit=7)
    if i in (5,8):
        save('绕过栏杆石柱',f,next_node=6)
        corner=ch.point(4942.4,616.4)
        f=cam.drift(c,f,corner,terrace,tol=1.2,limit=5)
        ensure(f.distance(corner)<2,'未能绕过栏杆石柱')
        f=cam.drift(c,f,goal(6),terrace,tol=1.25,limit=5)
        if not near(f,6) and near(f,8):
            save('从花坛外侧绕行',f,next_node=6)
            edge=ch.point(4940.1,621.7)
            f=cam.drift(c,f,edge,terrace,tol=.95,limit=4)
            ensure(f.distance(edge)<1.65,'花坛外侧无法通行')
            f=cam.drift(c,f,goal(6),terrace,tol=.96,limit=4)
        f=check(c,f,views,6)
        i=6
    if i==6:
        lift.permitted(m)
        ensure(not field_runner.ready(c),'跑图角色已变化')
        c.world()
        save('上伞待核验',f,node=6,next_node=7)
        with held_keys(c,'WD',interval=.055):
            with held_keys(c,' '):c.hold(.14)
            c.hold(.33)
        c.hold(1.6)
        f=check(c,ch.position(c,f,walk_only=True),views,7)
    save('已站上伞面',f,node=7,frames=2,next_node=None)
    return '已核实西侧伞面落点。未抓取、解谜或开箱'
