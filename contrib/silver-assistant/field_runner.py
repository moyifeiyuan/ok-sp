"""Optional local HUD profile for movement only. No lineup changes."""
from client import Stop,cv2,np
from vision import exploring

def profile():
    from atlas_store import WORLD
    return WORLD/'跑图角色.npz'

def state(a,refs):
    if a.shape!=(1080,1920,3) or not exploring(a):return ''
    def confidence(region,key):
        match=cv2.matchTemplate(region,refs[key],cv2.TM_CCOEFF_NORMED)
        return float(match.max())
    slots=[('1',a[775:833,169:224],a[814:844,170:201],''),
           ('2',a[884:935,93:146],a[919:954,92:124],'2')]
    seen=[]
    for slot,portrait,digit,suffix in slots:
        # The portrait of an exhausted member is grey but still matches by shape.
        if np.ptp(portrait[10:-10,10:-10],axis=2).mean()<10:continue
        active=confidence(portrait,'active'+suffix)
        idle=confidence(portrait,'standby'+suffix)
        if active>.84 and active-idle>.13:return 'active'+slot
        if idle>.84 and idle-active>.13 and confidence(digit,'digit'+suffix)>.78:seen.append(slot)
    return seen[0] if seen else ''

def ready(c):
    path=profile()
    if not path.exists():return False
    with np.load(path,allow_pickle=False) as src:
        refs={k:src[k] for k in ('active','standby','digit','active2','standby2','digit2')}
    a=state(c.grab(),refs)
    if a.startswith('active'):return False
    c.hold(.2)
    b=state(c.grab(),refs)
    if b.startswith('active'):return False
    if not a or a!=b:raise Stop('未核实已标定的跑图角色，检查一、二号位后再继续')
    c.world()
    if state(c.grab(),refs)!=b:raise Stop('切换前头像状态变化，未按键')
    c.log(f'切回已核对的 {b} 号位跑图角色')
    c.tap(b)
    c.hold(.8)
    for _ in range(5):
        if state(c.grab(),refs)=='active'+b:
            c.hold(.15)
            if state(c.grab(),refs)=='active'+b:return True
        c.hold(.25)
    raise Stop('无法确认跑图角色已上场，保留进度')
