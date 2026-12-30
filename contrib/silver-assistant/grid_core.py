"""Local visual survey of a scaffold above the north church grid. No item input."""
import math
from client import Stop,cv2,np
from growth import ensure
from vision import Page,exploring,words
import atlas_store as st
import chest_run as ch
import grid_lift as lift
import field_camera as cam
import field_runner

TARGET=lift.TARGET
FILE='教堂核心观察'
CENTER=960
TOL=38


def detect(a):
    # Locate a bright yellow centre under a cold glass rim. Reject competing
    # objects and the gold title ornament rather than choosing the brightest.
    if (not isinstance(a,np.ndarray) or a.dtype!=np.uint8 or a.shape!=(1080,1920,3)):return
    b,g,r=cv2.split(a[:780,326:1730].astype(np.float32))
    sparks=(r>222)&(g>175)&(b<.79*g)&(r>=g*.975)
    glass=(b>143)&(b>=g*1.018)&(b>=r*1.018)&(r>76)&(g>94)&(b<r*1.75)
    binary=cv2.dilate(sparks.astype(np.uint8),np.ones((7,7),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(binary)
    hits=[]
    for x,y,w,h,n in stats[1:]:
        if not (30<=w<=92 and 24<=h<=89 and .7<=w/h<=1.95 and n>=630):continue
        if sparks[y:y+h,x:x+w].sum()<255:continue
        u,v=int(x+w/2),int(y+h/2)
        if not (94<=u<glass.shape[1]-94 and 116<=v<=720):continue
        rim=glass[v-107:v-16,u-86:u+86]
        # Top and both sides of the glass square must be independently visible.
        if rim.sum()<1570 or rim.sum(axis=1).max()<48:continue
        left,right=rim[:,0:50],rim[:,-50:]
        if min(left.sum(axis=0).max(),right.sum(axis=0).max())<26:continue
        if not 130<=u<glass.shape[1]-130:continue
        # Sky through foliage has similar colours but extends past both edges.
        if max(glass[v-90:v,u-127:u-86].mean(),glass[v-90:v,u+86:u+127].mean())>.045:continue
        hits.append((u+326,v))
    if len(hits)==1:return hits[0]


def stair_anchor(frame):
    path=st.WORLD/'教堂北梯.npz'
    ensure(path.is_file() and path.resolve()==path and path.stat().st_size<=420000,'缺少教堂北侧石阶标定')
    with np.load(path,allow_pickle=False) as data:t=data['steps']
    ensure(t.dtype==np.uint8 and t.shape==(420,927),'北侧石阶标定无效')
    return landmark(frame,t,(858,350),360)


def landmark(frame,t,center,radius,*,reprojection=4):
    a=cv2.cvtColor(frame[140:902,260:1770],cv2.COLOR_BGR2GRAY)
    sift=cv2.SIFT_create(nfeatures=1300,contrastThreshold=.03)
    left,d1=sift.detectAndCompute(t,None)
    right,d2=sift.detectAndCompute(a,None)
    if d1 is None or d2 is None or len(right)<20:return False
    pairs=[i for i,j in cv2.BFMatcher().knnMatch(d1,d2,k=2) if i.distance<.72*j.distance]
    unique={q.trainIdx:q for q in sorted(pairs,key=lambda q:-q.distance)}
    if len(unique)<20:return False
    src=np.float32([left[q.queryIdx].pt for q in unique.values()])
    dst=np.float32([right[q.trainIdx].pt for q in unique.values()])
    mat,ok=cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=reprojection)
    if mat is None or ok.sum()<max(18,len(src)*.4) or not np.isfinite(mat).all():return False
    area=cv2.contourArea(cv2.convexHull(src[ok.ravel().astype(bool)]))
    return bool(area>18000 and .73<mat[0,0]<1.3 and abs(mat[0,1])<.145
                and math.dist(mat@[465,210,1],center)<radius)


def meters(a,zoom):
    ensure(exploring(a) and not ch.grid_departure(a),"离开电网事件或探索界面")
    page=Page(words(a,(8,372,553,589),zoom))
    page.guard()
    def row(w):return 82<=w.x<=175 and 506<=w.y<=537
    full=[w.s for w in page.items if row(w)]
    tight=words(a,(65,495,169,542),zoom)
    cropped=[w.s for w in tight if row(w)]
    ensure(not full or not cropped or full==cropped,'任务距离读数有冲突')
    d=ch.grid_distance(Page([w for w in page.items if not row(w)]+tight))
    return d if d is not None else ch.grid_distance(page)


def in_lane(f):
    return 4962<=f.x<=4983 and 615.2<=f.y<=626.2


def in_yard(f):
    return (lift.valid_fix(f) and in_lane(f)
            and abs(cam.error(175,f.angle))<=17)


def below(f):
    return (lift.valid_fix(f) and f.distance(ch.point(4976,588.4))<5
            and abs(cam.error(167,f.angle))<=12)


def ascent(c,f,save):
    # Map pixels overlap the bridge. Require the actual staircase before stepping.
    ensure(below(f),'未核实北梯起点')
    prev=None
    for i in range(2):
        a=c.grab()
        ensure(exploring(a) and stair_anchor(a) and not ch.grid_departure(a),'未确认北侧石阶和栏杆')
        if prev is not None:ensure(not np.array_equal(a[:950],prev[:950]),'北梯画面未更新')
        prev=a
        c.hold(.15)
    g=ch.position(c,f,walk_only=True)
    ensure(below(g) and g.distance(f)<1.7,'北梯起点变化')
    f=g
    for x,y in [(4978,599),(4978.5,608),(4979,619.5)]:
        goal=ch.point(x,y)
        for _ in range(4):
            d=f.distance(goal)
            if d<3:break
            ensure(4970<f.x<4985 and 583<f.y<621 and d<18,'离开北梯路线')
            save('登阶',f)
            c.walk(f.direction(goal),min(.74,max(.11,(d-1.5)/15)))
            c.hold(.32)
            g=ch.position(c,f,walk_only=True)
            ensure(lift.valid_fix(g) and g.distance(f)<16 and g.distance(goal)<d-.45,
                   '北梯移动受阻或定位不稳')
            f=g
        ensure(f.distance(goal)<3.5,'未到达石阶下一段')
    ensure(in_yard(f),'登阶后位置或朝向偏离')
    return f


def survey(c,f,look=False):
    ensure(in_yard(f),'未确认教堂内院位置')
    previous=None
    for zoom in (1.55,2.1,1.55,2.1):
        a=c.grab()
        distance=meters(a,zoom)
        if distance is None:
            previous=None
            c.hold(.25)
            continue
        ensure(2<=distance<=10,'超出电网观察距离')
        hit=detect(a) if look else None
        if look:ensure(hit is not None,'没有找到唯一的金色方块')
        if previous is not None:
            ensure(not np.array_equal(a[:950],previous[:950]) and distance==last_distance,
                   '电网事件或场景变化')
            if look:ensure(math.dist(hit,last_hit)<18,'方块位置不稳')
            break
        previous,last_distance,last_hit=a,distance,hit
        c.hold(.12)
    else:raise Stop('未连续核实故障电网距离和事件状态')
    g=ch.position(c,f,walk_only=True)
    ensure(in_yard(g) and g.distance(f)<1.6 and abs(cam.error(g.angle,f.angle))<2,'观察点变化')
    return g,distance,hit


def adjustment(f,hit):
    dx=hit[0]-CENTER
    if abs(dx)<=TOL:return
    # +D moves the camera to the right. The static landmark then moves left.
    q=cam.anchor(f,f.angle,max(-5,min(5,dx/52)))
    ensure(4963<q.x<4975 and 617<q.y<625,'进一步横移会离开观察带')
    return q


def record():
    import collection
    return collection.load(FILE)


def complete(d,ticket):
    return bool(d.get('ticket')==ticket and d.get('target')==TARGET and d.get('phase')=='横向对齐'
                and d.get('frames')==2 and type(d.get('dx')) is int and abs(d['dx'])<=TOL
                and type(d.get('dy')) is int and d.get('gripped') is False and d.get('solved') is False)


def run(c,at,ticket):
    m=at.db.get(TARGET)
    lift.permitted(m)
    c.begin()
    f=ch.position(c,walk_only=True)
    ensure(in_yard(f) or below(f),'请从北侧石阶下方或朝向脚手架的电网内院开始')
    ensure(not field_runner.ready(c),'跑图角色变化，请重新检查')
    d=dict(ticket=ticket,target=TARGET,start=[f.x,f.y],gripped=False,solved=False,collected=False,
           history=[],stairs=False)
    def save(phase,f,**kw):
        d.update(phase=phase,last=[f.x,f.y],**kw)
        st.write_json(st.WORLD/(FILE+'.json'),d)
    save('核实起点',f)
    if below(f):
        f=ascent(c,f,save)
        d['stairs']=True
    if f.x>4973 or f.y<618 or f.y>624:
        f,_,_=survey(c,f)
        save('复核内院',f)
        # The measured safe lane lies between the railing and the crates.
        q=ch.point(4970.4,621.9)
        f=cam.drift(c,f,q,in_lane,tol=1.6,limit=4)
        ensure(f.distance(q)<2.6,'未能进入观察带')
        c.hold(.5)
    last=None
    for i in range(4):
        f,dist,hit=survey(c,f,True)
        dx,dy=hit[0]-CENTER,hit[1]-540
        d['history'].append([f.x,f.y,dx,dy])
        q=adjustment(f,hit)
        save('横向对齐' if q is None else '观察方块',f,meters=dist,dx=dx,dy=dy,frames=2)
        if q is None:return f'方块已横向对齐，距画面中心水平 {dx}、垂直 {dy} 像素。未抓取、解谜或开箱'
        ensure(last is None or abs(dx)<last-5,'横向偏差没有减小，停止移动')
        ensure(i<3,'达到横移上限')
        last=abs(dx)
        f=cam.drift(c,f,q,in_lane,tol=.6,limit=2)
