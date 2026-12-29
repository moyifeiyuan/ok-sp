"""Return along the verified riverside street. No teleport, item, attack or F."""
from client import np,cv2,Stop
from growth import ensure
from vision import exploring
import field_runner as runner
import atlas_store as st
import chest_run as ch

ID='SP3817'
END=(3851.35,454.0)

def validate(at):
    m=at.db.get(ID)
    ensure(m is not None and m.item=='explore_pin' and m.floor=='surface' and
           m.dist(*END)<3,'需要匹配临河区街面实测点的本机底图')

def read_slots(a,refs):
    if a.shape!=(1080,1920,3) or not exploring(a):return None
    out=[]
    def match(region,key):
        return float(cv2.matchTemplate(region,refs[key],cv2.TM_CCOEFF_NORMED).max())
    for portrait,digit,k in [(a[775:833,169:224],a[814:844,170:201],''),
                             (a[884:935,93:146],a[919:954,92:124],'2')]:
        active,idle=match(portrait,'active'+k),match(portrait,'standby'+k)
        color=np.ptp(portrait[10:-10,10:-10],axis=2).mean()
        if color<5 and idle>.86 and idle-active>.13 and match(digit,'digit'+k)<.6:
            out.append('力竭')
        elif color>12 and active>.84 and active-idle>.13:out.append('在场')
        elif color>12 and idle>.84 and idle-active>.13 and match(digit,'digit'+k)>.78:
            out.append('可切换')
        else:return None
    return out if out.count('在场')<=1 else None

def stable(c,refs,*,finish=False):
    prev=None
    for _ in range(10 if finish else 5):
        a=c.grab()
        ensure(exploring(a),'离开探索画面，停止图钉任务')
        status=read_slots(a,refs)
        if status and status==prev and (not finish or '力竭' not in status):return status
        prev=status
        c.hold(.26)
    raise Stop('未连续核实一、二号位可用' if finish else '未连续认出一、二号位状态')

def on_street(f):
    return 3846<=f.x<=3967 and 443<=f.y<=465 and f.error<=.8 and f.count>=18

def walk(c,f,save):
    goal=ch.point(*END)
    stalls=0
    for i in range(23):
        ensure(on_street(f),'不在已核实的临河区直街范围内，未继续')
        if f.distance(goal)<3.2:return f
        ensure(i<22 and stalls<2,'直街受阻，未盲跳或强行接战')
        if runner.ready(c):
            f=ch.position(c,f,walk_only=True)
            continue
        old=f
        q=ch.point(max(goal.x,f.x-19),goal.y)
        c.walk(f.direction(q),min(.96,max(.13,(f.distance(q)-1.5)/15)))
        f=ch.position(c,old,walk_only=True)
        ensure(on_street(f) and f.distance(old)<23,'图钉路段发生位置跳变')
        stalls=stalls+1 if old.distance(goal)-f.distance(goal)<.95 else 0
        save('接近',f)
    raise Stop('直街寻路超限')

def summary(before,after):
    return [i+1 for i,(a,b) in enumerate(zip(before,after)) if a=='力竭' and b in ('在场','可切换')]

def run(c,at,ticket):
    validate(at)
    path=runner.profile()
    ensure(path.is_file(),'缺少本机跑图角色标定')
    with np.load(path,allow_pickle=False) as src:
        refs={k:src[k] for k in ('active','standby','digit','active2','standby2','digit2')}
    c.begin()
    f=ch.position(c,walk_only=True)
    ensure(on_street(f),'仅支持临河区图钉东侧已实测直街')
    before=stable(c,refs)
    def save(stage,p,**more):
        st.write_json(st.WORLD/'图钉恢复.json',dict(ticket=ticket,stage=stage,at=[p.x,p.y],id=ID,before=before,**more))
    save('开始',f)
    f=walk(c,f,save)
    c.hold(.85)
    after=stable(c,refs,finish=True)
    g=ch.position(c,f,walk_only=True)
    ensure(on_street(g) and g.distance(f)<2.5 and g.distance(ch.point(*END))<3.2,'图钉位置未稳定')
    revived=summary(before,after)
    save('可用',g,after=after,recovered=revived)
    return '已到图钉，一、二号位可用。'+('本次恢复 '+','.join(map(str,revived))+' 号位' if revived else '没有确认新的力竭恢复')
