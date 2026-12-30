"""SP2998 private calibration. A grab is not a puzzle or reward receipt."""
import math,time,json
from client import cv2,np,Stop
from vision import words,Page,exploring,score,same_spot
from growth import ensure
import atlas_store as st
import chest_run as ch
import field_camera as cam
import ash_flow as ash

def profile():
    file=st.WORLD/'光釜标定.npz'
    ensure(file.is_file(),'没有本机喷泉光釜标定')
    with np.load(file,allow_pickle=False) as data:
        result={}
        for k,h,w in [('orb',53,56),('wheel',31,134),('hook',29,69),('glint',59,59),('hint',51,252)]:
            t=data[k]
            ensure(t.dtype==np.uint8 and t.shape==(h,w,3) and t.std()>12,'光釜标定异常')
            result[k]=t
        return result

def with_key(ref):
    """Alternate keycap only. Keep the label, corners and OCR checks independent."""
    file=st.WORLD/'走廊钩索.npz'
    if not file.is_file():return ref
    try:
        with np.load(file,allow_pickle=False) as src:key=src['key']
    except (OSError,ValueError,KeyError,TypeError) as e:
        raise Stop('钩索按键标定不可读') from e
    ensure(key.shape==(19,15,3) and key.dtype==np.uint8 and key.std()>12,'钩索按键标定不正确')
    return dict(ref,additional_key=key)

def phase(page):
    page.guard()
    if not page.find('校准故障灯具',region=(120,396,205,442),minimum=.62):return ''
    if page.any('控制菲涅尔光釜') and not page.any('按下重置','移动菲涅尔'):return '调查前'
    if page.any('移动菲涅尔光釜') and page.any('串联光线') and page.any('按下重置') and not page.any('控制菲涅尔'):return '串联中'
    return ''

def state(a):
    return phase(Page(words(a,(8,372,553,589),1.55)))

def visible(a,profile):
    return not exploring(a) and cam.match(a[938:969,1738:1872],profile['wheel'])>.68

def controls(page):
    page.guard()
    return all(page.find(word,region=(1750,y-11,1850,y+11),minimum=.61)
               for word,y in [('拉近/推远',953),('投掷',996),('放下',1037)])

def holding(a,profile):
    if not visible(a,profile):return False
    page=Page(words(a,(1640,903,1919,1070),1.0))
    return hold_controls(a,page) and state(a)=='串联中'

def hold_controls(a,page):
    if controls(page):return True
    file=st.WORLD/'握持标定.npz'
    if not file.is_file() or not page.find('拉近/推远',region=(1750,942,1850,964),minimum=.68):return False
    with np.load(file,allow_pickle=False) as src:
        if not all(cam.match(a[y:y+31,1801:1848],src[key])>.72 for y,key in [(979,'cast'),(1021,'down')]):return False
    return True

def find_orb(a,ref):
    # Bright glass pattern and the beam to its right are both required.
    roi=a[398:700,711:1230]
    hit=None
    for z in np.arange(.76,1.24,.022):
        pat=cv2.resize(ref,None,fx=z,fy=z)
        _,v,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(roi,pat,cv2.TM_CCOEFF_NORMED))
        if v<.79:continue
        x,y=711+x+pat.shape[1]//2,398+y+pat.shape[0]//2
        if hit and math.dist((x,y),hit[1])>12:return None
        if not hit or v>hit[0]:hit=v,(x,y)
    if not hit:return None
    x,y=hit[1]
    if abs(x-960)>166 or abs(y-540)>85:return None
    ray=a[y-65:y+34,x+36:x+175].min(axis=2)>232
    if np.count_nonzero(ray.any(axis=0))<110 or ray.mean()>.38:return None
    return x,y

def near(f,margin=0):
    return f.distance(ch.point(3464,628))<54+margin and f.y>=589-margin

def stable_held(c,profile):
    prev=None
    for i in range(2):
        a=c.grab()
        ensure(holding(a,profile),'没有同时核实光釜目标及拉近、投掷、放下提示')
        f=ash.locator().solve(a[50:235,98:283])
        ensure(near(f,10),'已偏离喷泉')
        if prev:ensure(f.distance(prev)<2 and abs(cam.error(f.angle,prev.angle))<3,'光釜握持定位不稳定')
        prev=f
        c.hold(.1)
    return f

def prompt(a,ref):
    if not exploring(a):return False
    return all(cam.match(a[539+y:539+w,924+x:924+z],ref[y:w,x:z])>.90
               for x,y,z,w in [(6,10,36,40),(85,10,180,40)])

def investigate(c,profile,save):
    from field_runner import ready
    f=ch.position(c,walk_only=True)
    ensure(f.distance(ch.point(3456,614))<6,'不在调查点')
    ready(c)
    for z in [2.4,3.]:
        a=c.grab()
        ensure(prompt(a,profile['hint']) and state(a)=='调查前','未确认光釜调查')
        q=Page(words(a,(780,310,1490,839),1.3))
        q.guard()
        ensure(not q.any('确认','使用','购买','领取','交谈','拾取','传送','打开','对话'),'检测到其他交互')
        ensure(Page(words(a,(1045,525,1205,616),z)).find('调查',minimum=.56),'未确认调查提示')
        c.hold(.11)
    b=c.grab()
    ensure(prompt(b,profile['hint']) and same_spot(a,b,(1060,565),124,21),'调查目标变化')
    save('调查待核验',at=[f.x,f.y])
    c.tap('F',.12)
    c.hold(1.65)
    for _ in range(2):
        a=c.grab()
        ensure(exploring(a) and state(a)=='串联中','未确认进入光釜挑战')
        c.hold(.15)
    save('串联中',at=[f.x,f.y])

def grab(c,profile,save):
    f=ch.position(c,walk_only=True)
    ensure(f.distance(ch.point(3457,616))<6,'未到光釜抓取点')
    last=None
    for _ in range(2):
        a=c.grab()
        ensure(exploring(a) and state(a)=='串联中','未核实光束任务')
        spot=find_orb(a,profile['orb'])
        ensure(spot and (not last or math.dist(last,spot)<6),'未核实同一发光目标')
        p=Page(words(a,(1520,686,1915,1060),1.4))
        p.guard()
        ensure(p.any('抓取') and not p.any('投掷','放下','交谈','确认'),'抓取条件不符')
        last=spot
        c.hold(.15)
    b=c.grab()
    ensure(exploring(b) and same_spot(a,b,spot,26,24),'抓取前光釜外观变化')
    save('抓取待核验',at=[f.x,f.y])
    try:
        c.button('L',True)
        for _ in range(12):
            c.hold(.115)
            if visible(c.grab(),profile):break
    finally:c.button('L',False)
    c.hold(1.12)
    g=stable_held(c,profile)
    ensure(g.distance(f)<4,'抓取后位置变化')
    save('握持已核实',at=[g.x,g.y])
    return g

def record(stage,**fields):
    st.write_json(st.WORLD/'光釜进度.json',dict(stage=stage,target='SP2998',time=time.time(),**fields))

def carry(c,profile,targets,save):
    f=stable_held(c,profile)
    for xy in targets:
        q=ch.point(*xy)
        ensure(near(q),'放置点超出喷泉')
        stall=0
        for _ in range(9):
            d=f.distance(q)
            if d<3.1:break
            ensure(d<36 and stall<2,'搬运受阻或跨度过大')
            ensure(visible(c.grab(),profile),'握持提示发生变化')
            c._move(f.direction(q),min(1.12,max(.19,(d-1.6)/5.7)),lambda a:visible(a,profile),.087)
            c.hold(.49)
            a,b=c.grab(),c.grab()
            ensure(visible(a,profile) and visible(b,profile),'移动中失去握持确认')
            g,h=(ash.locator().solve(t[50:235,98:283]) for t in (a,b))
            ensure(g.distance(h)<2 and f.distance(h)<14 and near(h,10),'移动中定位异常')
            stall=stall+1 if h.distance(q)>d-.75 else 0
            f=h
            save('搬运中',at=[f.x,f.y])
        else:raise Stop('本段未抵达')
    return stable_held(c,profile)

def place(c,profile,xy,save):
    g=stable_held(c,profile)
    ensure(g.distance(ch.point(*xy))<4,'未到指定放置点')
    a=c.grab()
    ensure(visible(a,profile) and same_spot(a,c.grab(),(1810,1038),75,13),'放下提示变化')
    save('放置待核验',at=[g.x,g.y])
    try:
        c.button('R',True)
        c.hold(.11)
    finally:c.button('R',False)
    c.hold(1.22)
    for _ in range(2):
        ensure(exploring(c.grab()),'未确认放手')
        c.hold(.13)
    save('已放下，未核实光路',at=[g.x,g.y])

def hook_at(a,ref,*,region=(990,84,1480,224)):
    left,top,right,bottom=region
    if not (35<=left<right-65<=1850 and 6<=top<bottom-29<=945):return None
    roi=a[top:bottom,left:right]
    base=cam.edges(ref['hook'])
    edges=cam.edges(roi)
    m=cv2.matchTemplate(edges,base[2:-2,27:65],cv2.TM_CCOEFF_NORMED)
    _,v,_,(x,y)=cv2.minMaxLoc(m)
    if v<.85:return None
    m[max(y-7,0):y+8,max(x-7,0):x+8]=0
    if m.max()>.75:return None
    for l,t in ((27,45),(45,65)):
        part=edges[y:y+25,x+l-27:x+t-27]
        if cv2.matchTemplate(part,base[2:-2,l:t],cv2.TM_CCOEFF_NORMED)[0,0]<.84:return None
    x,y=x+left-27,y+top-2
    key=a[y-3:y+34,x-5:x+32]
    if score(key,ref['hook'][4:23,5:20])<.89:
        if 'additional_key' not in ref or score(key,ref['additional_key'])<.96:return None
    b,g,r=cv2.split(a[y+41:y+100,x:x+59].astype(np.int16))
    q=(r-b>46)&(g-b>33)&(r>175)
    if not all(24<patch.sum()<70 for patch in [q[:28,:28],q[:28,31:],q[31:,:28],q[31:,31:]]):return None
    return x,y

def hook_text(a,x,y):
    # 图标、两字轮廓和四角已定位，直接读固定字框，避免天空高亮引起的误分割。
    import vision
    if vision.engine is None:
        from rapidocr_onnxruntime import RapidOCR
        vision.engine=RapidOCR(use_angle_cls=False)
    tile=a[y+2:y+27,x+24:x+68]
    for roi in (tile,cv2.normalize(tile,None,0,255,cv2.NORM_MINMAX)):
        rows,_=vision.engine(roi,use_cls=False,use_det=False)
        if not rows or len(rows)!=1:return False
        row=rows[0]
        if not isinstance(row,(tuple,list)) or len(row) not in (2,3):return False
        text,confidence=row[-2:]
        if text!='钩索' or isinstance(confidence,bool):return False
        try:
            if not .55<=float(confidence)<=1:return False
        except (ValueError,TypeError,OverflowError):return False
    return True

def upper_profile(ref):
    """Optional local glass crop from an independently verified hook view."""
    file=st.WORLD/'光釜上层.npz'
    if not file.is_file():return ref
    try:
        with np.load(file,allow_pickle=False) as data:top=data['glass']
    except (OSError,ValueError,KeyError,TypeError) as e:
        raise Stop('上层光釜标定不可读') from e
    ensure(top.shape==(41,41,3) and top.dtype==np.uint8 and top.std()>12,'上层光釜标定异常')
    return dict(ref,glass=top)

def upper_ray(a,ref,hook):
    """Look for the incoming ray only. It says nothing about the outgoing ray."""
    if not hook or 'glass' not in ref:return None
    x,y=hook
    if not (950<x<1460 and 90<=y<220 and a.shape[0]>=460 and a.shape[1]>=1650):return None
    roi=a[y-87:y+15,x+5:x+168]
    m=cv2.matchTemplate(roi,ref['glass'],cv2.TM_CCOEFF_NORMED)
    _,v,_,(u,w)=cv2.minMaxLoc(m)
    if v<.64:return None
    m[max(0,w-10):w+11,max(0,u-10):u+11]=0
    if m.max()>.48:return None
    ox,oy=x+u+25,y+w-67
    if not (48<=ox-x<=132 and 12<=y-oy<=65):return None
    # Clouds can hide the middle of the beam. Require a narrow, continuous
    # streak at the inferred slope with contrast at BOTH ends.
    dx=np.arange(33,394)
    for slope in np.arange(.22,.53,.01):
        ys=oy+np.rint(dx*slope).astype(int)[:,None]+np.arange(-14,15)
        light=a[ys,(ox-dx)[:,None]].min(axis=2)
        # The beam pulses. At low intensity require both sides to be darker.
        peak=np.partition(light[:,10:19],-2,axis=1)[:,-2]
        border=np.maximum(light[:,:5].mean(axis=1),light[:,-5:].mean(axis=1))
        thin=(peak>206) & (peak>border+15)
        if ((peak>232) | thin).sum()<302:continue
        if thin[:80].sum()>=22 and thin[202:].sum()>=100 and thin.sum()>=143:
            return ox,oy
    return None

def above(f):
    # The path turns north behind the hedge. Its 2-D projection overlaps the street.
    return (f.distance(ch.point(3481,607))<15
            or (3470<=f.x<3502 and 575<=f.y<=610)
            or (3481<=f.x<=3512 and 610<f.y<=638 and abs((f.x-3481)-(f.y-607))<=10))

def check_return(c,f,stage,scene,save):
    if stage not in ('到达阳台','挑战已重置'):return False
    if above(f):
        if scene=='调查前':
            active(c,scene)
            g=ch.position(c,walk_only=True)
            ensure(g.distance(f)<2 and above(g),'复核挑战时位置变化')
            save('挑战已重置',at=[g.x,g.y])
            return True
        raise Stop('仍在阳台附近，未重新寻路或调查')
    if scene=='串联中':ensure(f.x<3475,'上次登台尚未复核')
    return False

def aligned(f):
    return (f.distance(ch.point(3473,632))<4 and
            f.distance(ch.point(3474,632))<3.2 and abs(cam.error(-23,f.angle))<6)

def ascend(c,ref,save):
    from field_runner import ready
    f=ch.position(c,walk_only=True)
    ensure(aligned(f),'未到钩索起点或朝向不符')
    ready(c)
    last=None
    rays=[]
    for _ in range(2):
        a=c.grab()
        ensure(exploring(a) and state(a)=='串联中','未核实光釜挑战')
        spot=hook_at(a,ref)
        ensure(spot and (last is None or math.dist(spot,last)<4),'钩索标记未确认')
        x,y=last=spot
        ensure(hook_text(a,x,y),'未确认钩索文字')
        rays.append(upper_ray(a,ref,spot))
        q=Page(words(a,(740,312,1525,858),1.35))
        q.guard()
        ensure(not q.any('确认','使用','购买','调查','领取','交谈','拾取','传送','打开','对话'),'检测到其他提示')
        c.hold(.12)
    b=c.grab()
    ensure(exploring(b) and hook_at(b,ref)==spot and same_spot(a,b,(x+34,y+14),33,14),'钩索目标变化')
    rays.append(upper_ray(b,ref,spot))
    incoming=all(rays) and max(math.dist(k,rays[0]) for k in rays)<5
    if 'glass' in ref:ensure(incoming,'未稳定看到上层光釜的入射光，未登台')
    proof=dict(incoming=incoming,orb=list(rays[0]) if incoming else None)
    save('登台待核验',at=[f.x,f.y],**proof)
    fresh=c.grab()
    ensure(exploring(fresh) and hook_at(fresh,ref)==spot
           and same_spot(b,fresh,(x+34,y+14),33,14),'落盘后钩索目标变化，未按键')
    if incoming:
        latest=upper_ray(fresh,ref,spot)
        ensure(latest and math.dist(rays[0],latest)<5,'落盘后光路变化，未按键')
    c.tap('F',.135)
    c.hold(3.7)
    h=ch.position(c,walk_only=True)
    ensure(h.distance(ch.point(3481,607))<6 and state(c.grab())=='串联中','未核实钩索落点')
    j=ch.position(c,walk_only=True)
    ensure(j.distance(h)<2 and j.distance(ch.point(3481,607))<6 and j.distance(f)>18
           and abs(cam.error(j.angle,f.angle))<8,'登台后位置或朝向不稳定')
    active(c,'串联中')
    save('到达阳台',at=[j.x,j.y],**proof)
    return j

POINT='SP2998'
WAIT={'调查待核验','抓取待核验','放置待核验','登台待核验','握持已核实','搬运中'}
STAGES=WAIT|{'已放下，未核实光路','串联中','到达阳台','挑战已重置','寻路','转向'}

def validate(m):
    ensure(m is not None and m.id==POINT and m.walkable and m.item=='explore_calibrate'
           and (m.x,m.y)==(3446,627),'需要本机 SP2998 喷泉光釜点位')

def history():
    path=st.WORLD/'光釜进度.json'
    if not path.exists():return {}
    try:
        d=json.loads(path.read_text('utf8'))
        ensure(isinstance(d,dict) and d.get('target')==POINT and d.get('stage') in STAGES,'光釜断点无法核实')
        return d
    except (ValueError,TypeError,OSError):raise Stop('光釜断点无法读取')

def outcome(ticket,exc=None):
    try:d=history()
    except Stop:return '待核验'
    if d.get('stage') in WAIT:return '待核验'
    if exc is not None:return '停止'
    if d.get('ticket')==ticket and d.get('stage')=='到达阳台':return '结束'
    return '目标未达'

def active(c,expected):
    for _ in range(2):
        a=c.grab()
        ensure(exploring(a) and state(a)==expected,'光釜提示不稳定或任务变化')
        c.hold(.09)

def run(c,at,ticket):
    """Verified subtask only. Cannot count a balcony arrival as puzzle completion."""
    m=at.db.get(POINT)
    validate(m)
    ref=upper_profile(with_key(profile()))
    cam.observer()
    h=history()
    stage=h.get('stage')
    ensure(st.progress().get(POINT) not in ch.FINAL,'喷泉点位已处理或待核验')
    ensure(stage not in WAIT or stage in ('调查待核验','登台待核验'),'上次握持或放下尚未核实，未重按')
    def save(name,**fields):
        record(name,ticket=ticket,solved=False,**fields)
        c.log('喷泉光釜 '+name)
    from field_runner import profile as runner
    ensure(runner().is_file(),'缺少本机跑图角色标定')
    c.begin()
    f=ch.position(c,walk_only=True)
    landing=ch.point(3481,607)
    scene=state(c.grab())
    if stage=='登台待核验':
        active(c,'串联中')
        ensure(f.distance(landing)<5 and abs(cam.error(-23,f.angle))<8,'上次登台尚未核实，未重按')
        # 楼下也能投影到同一点，不能仅凭平面坐标补发成功回执。
        raise Stop('上次登台缺少连续落点证据，未重按')
    if stage=='调查待核验':
        active(c,'串联中')
        ensure(f.distance(ch.point(3456,614))<7,'上次调查未能核对')
        save('串联中',at=[f.x,f.y])
        scene='串联中'
    if check_return(c,f,stage,scene,save):
        return '挑战已重置，仍在阳台附近。回到地面喷泉后再调查'
    if not scene:
        ensure(f.distance(m)>20,'未核准当前挑战，不在近处盲走')
        save('寻路',at=[f.x,f.y])
        ch.approach_puzzle(c,at,m,ticket)
        f=ch.position(c,walk_only=True)
        scene=state(c.grab())
    ensure(scene in ('调查前','串联中'),'未发现喷泉光釜挑战')
    middle=ch.point(3468,620)
    ensure(f.distance(middle)<34,'偏离光釜广场')
    allowed=lambda q:3440<q.x<3496 and 589<q.y<651
    if scene=='调查前':
        active(c,scene)
        cam.ready(c)
        # 6 m 时任务栏已出现，调查入口还未出现。先核实提示，必要时稍向光源接近。
        if f.distance(ch.point(3456,614))>=5 or not prompt(c.grab(),ref['hint']):
            f=cam.drift(c,f,ch.point(3453.5,614),allowed,tol=1.8)
            c.hold(.62)
        investigate(c,ref,save)
    active(c,'串联中')
    ensure(st.progress().get(POINT) not in ch.FINAL,'目标状态变化')
    save('转向',at=[f.x,f.y])
    if aligned(f) and hook_at(c.grab(),ref):
        c.log('已在钩索起点，直接复核目标')
    else:
        f=cam.turn(c,middle,-23,allowed,tol=4.6)
        f=cam.drift(c,f,ch.point(3474,632),allowed,tol=2.4)
    ensure(aligned(f),'未对准钩索')
    active(c,'串联中')
    ascend(c,ref,save)
    return '已核实从喷泉经钩索到达阳台，光路和宝箱尚未核实'
