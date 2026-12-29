"""Free-roam fountain hunt, an explicit job independent of character upgrades."""
import math,time,json,re
from collections import Counter,defaultdict,deque
from client import Stop,cv2
from bg_capture import WindowFrames
from vision import exploring,Word,ocr_engine
from growth import ensure
import ash_flow as ash
import chest_run as ch
import atlas_store as store

# Street intersections along the two carriageways, outside the fenced park.
AVENUE=((2265,665),(2283,748),(2306,797),(2375,804),(2470,823),(2556,834),(2647,853),
        (2730,882),(2816,914),(2903,940),(3004,968),(3112,1011),(3188,1025),(3260,1020),
        (3308,1001),(3312,936),(3315,855),(3328,781),(3344,734),*ash.FOUNTAIN[1:7])
ENTRY=((3517,694),(3516,678),(3510,657),ash.WOLF)
NORTH=ash.RIVER[-1]
EAST=(3724,312)
RIVERSIDE=((3530,638),(3500,642),(3485,635),(3470,609),(3469,588),(3471,567),*ash.RIVER[:-4],(3719,293),(3712,302),EAST,*ash.RIVER[-4:])
def riverline(f):
    here=f.x,f.y
    if math.dist(here,NORTH)<39 and f.y<=310:return ()
    dist,i=min((math.dist(here,p),idx) for idx,p in enumerate(RIVERSIDE))
    ensure(dist<120,'偏离已知河岸路线')
    if math.dist(here,EAST)<16:i=RIVERSIDE.index(EAST)
    elif dist<14 and RIVERSIDE[i]!=EAST:i+=1
    return RIVERSIDE[i:]

def approach(f):
    if f.x>3535 and f.y<656:return RIVERSIDE[:2]
    if f.y<658 and math.dist((f.x,f.y),ash.WOLF)<40:return []
    if f.y>=682:return ENTRY
    if f.y>=663:return ENTRY[1:]
    return ENTRY[2:]

def route(f):
    here=(f.x,f.y)
    if math.dist(here,ash.WOLF)<85 and f.y<696:return approach(f)
    gap,i=min((math.dist(xy,here),i) for i,xy in enumerate(AVENUE))
    if gap>97:
        ensure(math.dist(here,AVENUE[-1])<=600,'请先到桥头岗至临河区沿街路线附近')
        return [AVENUE[-1],*ENTRY]
    if gap<20:i+=1
    return AVENUE[i:]+ENTRY

def east_probe(c,f,report):
    # The marker is beside the pedestal. Enemies approach from the outer railing.
    q=ch.point(*EAST)
    for _ in range(4):
        d=f.distance(q)
        if d<=3.4:break
        ensure(d<20,'不在河岸东侧栏杆附近')
        if not exploring(c.grab()):raise ch.Encounter('东侧场景改变，等待核实')
        c.walk(f.direction(q),min(.8,max(.13,(d-2)/17)))
        new=ch.position(c,f,walk_only=True)
        report.update(steps=report['steps']+1,last=[new.x,new.y])
        ch.checkpoint(report)
        f=new
        if f.distance(q)>d-1:break
    if f.distance(q)<=5.6:
        c.hold(1.6)
        if not exploring(c.grab()):raise ch.Encounter('东侧场景改变，等待核实')
        f=ch.position(c,f,walk_only=True)
        ensure(f.distance(q)<11,'河岸东侧等待期间位置变化')
    return f

def encounter_near(report,ticket,dest):
    if report.get('ticket')!=ticket or not report.get('last'):return False
    if math.dist(report['last'],dest)<=83:return True
    return (tuple(dest)==NORTH and report.get('waypoint') in (list(EAST),[3712,302],[3712,306])
            and math.dist(report['last'],EAST)<24)

def navigate(c,ticket,j):
    from field_runner import ready
    c.begin()
    ready(c)
    f=ch.position(c,walk_only=True)
    if f.y<563 and min(f.distance(ch.point(*xy)) for xy in ash.RIVER)<90:
        j.move('navigate','已在河岸路线',destination=list(NORTH))
    dest=tuple(j.data['destination'])
    river=dest==NORTH
    line=riverline(f) if river else route(f)
    path=store.WORLD/'寻怪路线.json'
    old=json.loads(path.read_text('utf8')) if path.is_file() else {}
    if old.get('ticket')!=ticket:old={}
    report=dict(ticket=ticket,mode='hunt',target='wolf',phase='沿街寻路',
                steps=old.get('steps',0),reroutes=old.get('reroutes',0),last=[f.x,f.y])
    ch.checkpoint(report)
    for i,xy in enumerate(line):
        if xy!=EAST and f.distance(ch.point(*xy))<7:continue
        ensure(report['steps']<375,'寻怪单程已达步数上限')
        report.update(leg=None,trail=[],target_reroutes=0,segment=i,waypoint=xy)
        ch.checkpoint(report)
        goal=ash.world_point(*xy)
        try:
            if xy!=EAST or f.distance(goal)>9:f=ch.travel(c,goal,f,report)
            if xy==EAST:f=east_probe(c,f,report)
        except ch.Blocked as e:
            if xy in ENTRY:raise Stop('喷泉入口受阻，未确认抵达') from e
            # A single tree or cart may cover the intermediate coordinate.
            # Only skip it when the next street point is within the same reach.
            if i+1>=len(line):raise Stop(str(e)) from e
            f=ch.position(c,walk_only=True)
            ensure(f.distance(goal)<23 and f.distance(ch.point(*line[i+1]))<135,str(e))
            c.log('途经点落在障碍边，重新规划到下一个街口')
    ensure(math.dist(dest,(f.x,f.y))<40 and f.y<(315 if river else 658),'未核实抵达聚集区')
    report.update(phase='河岸附近' if river else '喷泉附近',last=[f.x,f.y])
    ch.checkpoint(report)
    return f

CLAWS=('劣质的铁血爪牙','完整的铁血爪牙','珍稀的铁血爪牙')
RECEIPT='寻怪材料.json'


class Job:
    def __init__(self,ticket):
        self.file=store.WORLD/RECEIPT
        data=json.loads(self.file.read_text('utf8')) if self.file.is_file() else {}
        self.data=data if data.get('ticket')==ticket else dict(ticket=ticket,destination=list(ash.WOLF),phase='start')
    def move(self,phase,note,**kw):
        self.data.update(phase=phase,note=note,updated=int(time.time()),**kw)
        store.write_json(self.file,self.data)
    def status(self,exc=None):
        phase=self.data['phase']
        if phase in ('active','receipt','unclear'):return '待核验'
        if exc:return '停止'
        if phase=='verified' and self.data.get('drops'):return '结束'
        return '目标未达'

def rows(items):
    # Join only tokens on a single game ticker row, with an explicit amount.
    for row in range(4):
        yy=30+42*row
        group=sorted((w for w in items if abs(w.y-yy)<=12 and w.x<=169 and w.score>=.72),key=lambda w:w.x)
        s=''.join(w.s for w in group)
        match=re.fullmatch(r'([\u4e00-\u9fff]{2,8})[×Xx*]([1-9][0-9]?)',s)
        if match:yield row,match[1],int(match[2])

def recognize_lines(crops):
    engine=ocr_engine()
    # RapidOCR 1.2 and 1.4 use different attribute names for the same recognizer.
    read=getattr(engine,'text_recognizer',None) or getattr(engine,'text_rec',None)
    ensure(callable(read),'离线识别器不支持逐行读取')
    return read(crops)

def steady_amount(shots,row,start,end):
    if shots is None or end-start>16:return False
    y=LINES[row]
    reference=None
    for img in shots[start:end+1]:
        if not readable(img,y):return False
        # The quantity stays still while the item name slides. Compare the
        # same high-contrast strokes throughout, not just at the two ends.
        mask=cv2.inRange(img[y-8:y+11,109:153],(194,194,194),(255,255,255))
        if not 22<=cv2.countNonZero(mask)<=290:return False
        if reference is None:reference=mask
        elif float(cv2.matchTemplate(mask,reference,cv2.TM_CCOEFF_NORMED)[0,0])<.90:return False
    return reference is not None

def leading_word(shots,row,first):
    # Early frames can have a legible grade while the initially adjacent
    # quantity is still moving in. Supply a name only, never a quantity vote.
    y=LINES[row]
    names=set()
    for index in range(max(0,first-4),first+1):
        if not steady_amount(shots,row,index,first):continue
        img=shots[index]
        results,_=recognize_lines([img[k-12:k+15,:87] for k in LINES])
        if len(results)!=len(LINES):return set()
        t,v=results[row]
        if v>=.78:
            names.update(name for name in CLAWS if ''.join(t.split())==name[:5])
    return names

def material(frames,shots=None):
    # Ticker text scrolls. Require the same row, a unique grade, the full
    # suffix and a corroborated count. Never sum across views of the same row.
    seen=defaultdict(list)
    first={}
    last={}
    for index,items in enumerate(frames):
        for row,part,n in rows(items):
            if any(part in name+name for name in CLAWS):
                # An unreadable frame may interrupt a scroll. Never join separate bursts.
                if row in last and index-last[row]>4 and not steady_amount(shots,row,last[row],index):return {}
                first.setdefault(row,index)
                last[row]=index
                seen[row].append((part,n))
    result={}
    for row,record in seen.items():
        counts=Counter(n for _,n in record)
        n,votes=counts.most_common(1)[0]
        if votes<2 or len(counts)!=1:continue
        parts=[p for p,_ in record]
        options=[name for name in CLAWS if all(p in name+name for p in parts)]
        if len(options)!=1:continue
        name=options[0]
        if not any('爪牙' in p for p in parts):continue
        if not any(name[:2] in p for p in parts):
            if (shots is None or sum(name[1:5] in p for p in parts)<2 or
                not any('爪牙'+name[0] in p for p in parts) or
                leading_word(shots,row,first[row])!={name}):continue
        if sum('铁血' in p or '爪牙' in p for p in parts)<2:continue
        if name in result:return {}
        result[name]=n
    return result

class Ticker:
    """Record only the right-side ticker during confirmed combat, including while keys are held."""
    def __init__(self):
        self.samples=deque(maxlen=88)
        self.next_at=0
    def __call__(self,bgra,stamp):
        if stamp<self.next_at:return
        h,w=bgra.shape[:2]
        part=bgra[round(378*h/1080):round(574*h/1080),round(1672*w/1920):round(1890*w/1920),:3]
        self.samples.append((stamp,cv2.resize(part,(218,196))))
        self.next_at=stamp+.135
    def tail(self):
        if not self.samples:return []
        return [img for t,img in self.samples if self.samples[-1][0]-t<=12]

LINES=(30,72,114,156)

def readable(img,y):
    mask=cv2.inRange(img[y-13:y+14],(154,154,154),(255,255,255))
    return cv2.countNonZero(mask[:,:96])>=38 and cv2.countNonZero(mask[:,106:158])>=13

def has_text(img):
    return any(readable(img,y) for y in LINES)

def read_batch(shots):
    # Read each scrolling line as a unit. The normal detector tends to split
    # the short "x1" into a separate low-confidence box. One vote per frame.
    import hashlib
    frames=[]
    seen=set()
    observed=set()
    ended=set()
    for img in shots:
        ended.update(line for line in observed if not readable(img,LINES[line]))
        digest=hashlib.sha256(img).digest()
        if digest in seen or not has_text(img):
            frames.append([])
            continue
        seen.add(digest)
        items=[]
        for width,pad in ((150,12),(158,13)):
            results,_=recognize_lines([img[y-pad:y+pad+3,:width] for y in LINES])
            if len(results)!=len(LINES):return {}
            batch=[Word(''.join(t.split()),75,y,float(v)) for (t,v),y in zip(results,LINES) if readable(img,y)]
            items.extend(rows(batch))
        frame={}
        for line,part,n in items:
            options={name for name in CLAWS if part in name+name}
            if not options:continue
            if line in frame:
                other,amount=frame[line]
                if n!=amount or not any(other in name+name for name in options):return {}
                if len(other)>=len(part):continue
            frame[line]=part,n
        if ended.intersection(frame):return {}
        observed.update(frame)
        frames.append([Word(f'{part}×{n}',75,LINES[line]) for line,(part,n) in frame.items()])
    return material(frames,shots)

def valid_ticket(ticket):
    return type(ticket)==str and bool(re.fullmatch('[0-9a-f]{32}',ticket))

def evidence_dir(ticket):
    ensure(valid_ticket(ticket),'寻怪凭据编号无效')
    folder=store.WORLD/'寻怪凭据'/ticket
    ensure(folder.resolve()==folder,'凭据目录不可重定向')
    return folder

def archive(ticket,shots):
    import hashlib
    path=evidence_dir(ticket)
    path.mkdir(parents=True,exist_ok=False)
    digest=hashlib.sha256()
    for i,img in enumerate(shots):
        raw=cv2.imencode('.png',img)[1].tobytes()
        digest.update(raw)
        (path/f'{i:03}.png').write_bytes(raw)
    return dict(count=len(shots),sha256=digest.hexdigest())

def review(ticket,expected=None):
    """Read only cropped images under a single map-scoped ticket, never press or modify anything."""
    import hashlib
    import numpy as np
    path=evidence_dir(ticket)
    if not path.is_dir():return {},0
    pictures=sorted(path.glob('*.png'))
    if not 26<=len(pictures)<=114:return {},0
    width=len(pictures[0].stem)
    if width not in (2,3):return {},0
    digest=hashlib.sha256()
    frames=[]
    for i,p in enumerate(pictures):
        if p.name!=f'{i:0{width}}.png' or p.resolve()!=p:return {},0
        with p.open('rb') as stream:raw=stream.read(200001)
        if (len(raw)>200000 or raw[:8]!=b'\x89PNG\r\n\x1a\n' or raw[12:24]!=b'IHDR\x00\x00\x00\xda\x00\x00\x00\xc4'):
            return {},0
        img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)
        if img is None or img.dtype!=np.uint8 or img.shape!=(196,218,3):return {},0
        digest.update(raw)
        frames.append(img)
    if expected is not None and expected!=dict(count=len(frames),sha256=digest.hexdigest()):return {},0
    return read_batch(frames),len(frames)

def finish(j,drops):
    if drops:
        j.move('verified','已核实掉落 '+'、'.join(f'{name} ×{n}' for name,n in drops.items()),drops=drops)
    else:j.move('unclear','已退出战斗，未核实爪牙掉落，本次不追打',drops={})
    return j.data['note']

def settle(c,j,tail):
    j.move('receipt','战斗已结束，核实右侧材料')
    # Capture first, then OCR. The HUD may switch back after the ticker starts.
    shots=list(tail)
    for _ in range(26):
        shots.append(c.grab()[378:574,1672:1890].copy())
        c.hold(.102)
    evidence=archive(j.data['ticket'],shots)
    j.move('receipt','原图已保存，读取同一场掉落',evidence=evidence)
    c.check()
    drops=read_batch(shots)
    c.check()
    return finish(j,drops)

def combat(c,j):
    source=getattr(c,'frames',None)
    ticker=Ticker() if isinstance(source,WindowFrames) else None
    try:return fight(c,j,source,ticker)
    finally:
        if ticker is not None:source.unsubscribe(ticker)

def fight(c,j,source,ticker):
    subscribed=False
    lost=valid=world=0
    tail=deque(maxlen=6)
    for step in range(152):
        a=c.grab()
        tail.append(a[378:574,1672:1890].copy())
        if exploring(a):
            world+=1
            valid=0
            if world>=2 and j.data['phase']=='active':
                if subscribed:
                    source.unsubscribe(ticker)
                    c.check()
                    # Never count one capture twice by mixing the two frame streams.
                    tail=ticker.tail()
                return settle(c,j,tail)
            if world>=12:break
            c.hold(.16)
            continue
        world=0
        if not ch.hud(a):
            valid=0
            lost+=1
            if lost>=12:break
            c.hold(.26)
            continue
        valid+=1
        if valid<2:continue
        lost=0
        if j.data['phase']!='active':j.move('active','连续确认战斗界面，开始输出')
        if ticker is not None and not subscribed:
            source.subscribe(ticker)
            subscribed=True
        ash.attack(c,step-1)
    raise Stop('未连续核实战斗或未正常结束，停止输出')

def scout(c,j,f):
    dest=tuple(j.data['destination'])
    targets=((3482,629),(3471,611),(3490,634)) if dest==ash.WOLF else ((3642,276),(3640,286),(3655,282),(3667,292),(3675,310))
    def near():
        return math.dist((f.x,f.y),dest)<68
    for xy in targets:
        q=ch.point(*xy)
        stuck=0
        for _ in range(5):
            if not exploring(c.grab()):return True
            if c.direction(c.grab()):break
            d=f.distance(q)
            if d<(3.1 if xy==(3642,276) else 7):break
            c.walk(f.direction(q),min(.8,max(.13,(d-3)/18)))
            if not exploring(c.grab()):return True
            try:new=ch.position(c,f,walk_only=True)
            except Stop as e:
                if isinstance(e,ch.Encounter):return True
                raise
            stuck=stuck+1 if new.distance(q)>d-1.4 else 0
            f=new
            ensure(near(),'偏离聚集区，停止探查')
            if stuck>=2:break
        if not exploring(c.grab()):return True
        if xy==(3642,276):
            c.hold(.65)
            if not exploring(c.grab()):return True
        if c.ring(2):break
    for _ in range(7):
        if not exploring(c.grab()):return True
        v=c.ring(3)
        if not v:break
        if not v[0] or v[2]>=108:break
        k=('W','WD','D','SD','S','SA','A','WA')[round(v[1]/45)%8]
        c.walk(k,.37)
        if not exploring(c.grab()):return True
        last=f
        f=ash.reliable(c,last)
        ensure(near() and f.distance(last)<28,'追踪中位置异常')
        if f.distance(last)<1.5:break
    if exploring(c.grab()) and c.ring(3) and c.lens(0):c.hold(1.6)
    return not exploring(c.grab())

def run(c,ticket):
    j=Job(ticket)
    if j.data['phase']=='receipt' and j.data.get('evidence'):
        drops,count=review(ticket,j.data['evidence'])
        if count:return finish(j,drops)
    if j.data['phase'] in ('verified','unclear','receipt','absent'):return j.data['note']
    if j.data['phase'] in ('wolf_fight','active'):
        c.begin()
        return combat(c,j)
    for _ in range(2):
        j.move('navigate','正在沿街寻找狼人')
        try:here=navigate(c,ticket,j)
        except ch.Encounter:
            path=store.WORLD/'寻怪路线.json'
            r=json.loads(path.read_text('utf8')) if path.is_file() else {}
            if not encounter_near(r,ticket,j.data['destination']):raise
            j.move('wolf_fight','聚集区遭遇战斗，等待确认')
            return combat(c,j)
        j.move('scan','已到聚集区，探查附近目标',at=[here.x,here.y])
        if scout(c,j,here):
            j.move('wolf_fight','附近场景变化，重新核实战斗')
            return combat(c,j)
        if tuple(j.data['destination'])==NORTH:break
        j.move('navigate','喷泉没有核实到狼人，转向河岸',destination=list(NORTH))
        c.log(j.data['note'])
    j.move('absent','未确认可交战对象，保留位置')
    return j.data['note']
