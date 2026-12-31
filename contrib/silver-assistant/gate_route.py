"""Dynamic gates. A nearby marker or a static opening alone never proves a closed door."""
import hashlib
import json
import math
from functools import lru_cache

import atlas_store as st
from client import cv2, np, Stop

_INDEX='1ee8181a6f52b3baf92c70f09aba4d4796fb522c5bf516c522ab7dcbc61d125c'
_BARS='dc4b3b0346c79c94b0260f0ca8c02d40a0ad7d108413975a2ad48706c14d1601'


def _read(name,digest,limit):
    p=st.WORLD/name
    try:
        if p.is_file() and p.resolve()==p and p.stat().st_size<=limit:
            data=p.read_bytes()
            if hashlib.sha256(data).hexdigest()==digest:return data
    except (OSError,RuntimeError):
        pass
    return None


@lru_cache(maxsize=1)
def _decode(data,rev):
    if not data:return {}
    obj=json.loads(data)
    if obj['revision']!=rev or obj['schema']!=1:return {}
    return obj['gates']


def index():
    return _decode(_read('电门空间.json',_INDEX,16384),st.REV)


def describe(m):
    if m.item!='explore_doorlock' or not m.walkable:return None
    row=index().get(m.id)
    if not row or row['at']!=[m.x,m.y]:return None
    return dict(instance=row['instance'],points={k:list(p) for k,p in row['points'].items()},
                coordinates='平面地图像素和世界高度',yaw=row['yaw'],verified=False,
                state='需现场核实',chest_linked=False)


def crossing(row,f,goal,*,near=False):
    # Beam coordinates, in map pixels. Only detect a short approach across the central opening.
    x,y,_=row['points']['gate']
    limit=19 if near else 10
    if abs(f.x-x)>limit or abs(f.y-y)>limit:return False
    a=math.radians(row['yaw'])
    cs,sn=math.cos(a),math.sin(a)
    def local(p):
        return (p.x-x)*cs+(p.y-y)*sn,(p.y-y)*cs-(p.x-x)*sn
    u,v=local(f)
    r,s=local(goal)
    if near:
        # The two end poses can fall inside the arrival radius on opposite sides of a gate.
        # This is only a veto. A parallel pass or a goal at the gate itself is not a crossing.
        if not (v*s<0 and abs(v-s)>1 and abs(s)>.25):return False
    elif not (.65<=abs(v)<=4.5 and abs(u)<=6 and v*s<0 and abs(s)>1):return False
    return abs(u+(r-u)*v/(v-s))<=5.75


def _warped(gray,ref):
    # One planar panel, viewed from the next spot on the pavement. Use only to veto a step.
    view=gray[:460,:363]
    sift=cv2.SIFT_create(contrastThreshold=.018)
    before,d=sift.detectAndCompute(ref,None)
    after,e=sift.detectAndCompute(view,None)
    if d is None or e is None or min(len(d),len(e))<14:return None
    good=[a for a,b in cv2.BFMatcher().knnMatch(d,e,k=2) if a.distance<.74*b.distance]
    hits={a.trainIdx:a for a in sorted(good,key=lambda m:-m.distance)}
    if len(hits)<14:return None
    x=np.float32([before[a.queryIdx].pt for a in hits.values()])
    y=np.float32([after[a.trainIdx].pt for a in hits.values()])
    h,mask=cv2.findHomography(x,y,cv2.RANSAC,2.5)
    if h is None or not np.isfinite(h).all() or mask.sum()<max(12,len(x)*.36):return None
    if cv2.contourArea(cv2.convexHull(x[mask[:,0]==1]))<12800:return None
    src=np.float32([[0,0],[168,0],[168,336],[0,336]])[:,None]
    dest=cv2.perspectiveTransform(src,h)[:,0]
    if not (np.isfinite(dest).all() and np.all(dest>=0) and np.all(dest<[363,460])
            and cv2.isContourConvex(dest) and 17000<cv2.contourArea(dest,oriented=True)<90000
            and min(dest[1,0]-dest[0,0],dest[2,0]-dest[3,0])>75
            and min(dest[3,1]-dest[0,1],dest[2,1]-dest[1,1])>160):return None
    aligned=cv2.warpPerspective(view,h,(169,337),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    votes=[float(cv2.matchTemplate(aligned[i:i+108],ref[i:i+108],cv2.TM_CCOEFF_NORMED)[0,0])
           for i in (0,108,216)]
    if min(votes)<.46 or max(votes)<.70 or np.mean(votes)<.60:return None
    return tuple(float(v) for v in dest.ravel()),round(float(np.mean(votes)),4)


def _bars(a,ref):
    if a.shape!=(1080,1920,3):return None
    gray=cv2.cvtColor(cv2.resize(a[100:965,160:1760],(960,519)),cv2.COLOR_BGR2GRAY)
    hits=[]
    for y,b in ((4,92),(102,238),(236,335)):
        x0,y0=75,63+y
        patch=ref[y:b,:]
        _,score,_,(x1,y1)=cv2.minMaxLoc(cv2.matchTemplate(
            gray[y0-36:63+b+36,x0-36:x0+169+36],patch,cv2.TM_CCOEFF_NORMED))
        if not .87<=score<=1.00001:return _warped(gray,ref)
        hits.append((x1-36,y1-36,score))
    if any(math.dist(h[:2],hits[0][:2])>4 for h in hits[1:]):return None
    return hits[0][:2],min(h[2] for h in hits)


_VIEWS=((4175.17,811.94,'电门斜视_SP3555.png','ec0aa6de919e4933abbd2be51a675bc4ebe823d6ae77b8aaea1423cce120821e'),
        (4171.8,813.15,'电门门栏_SP3555.png',_BARS),
        (4177.63,812.29,'电门门柱旁_SP3555.png','85e0c9c5abcce1e5045b37e34104d80aac48b683abbbd5d51ca6f7128534b845'))


def _pose(f):
    if abs(f.angle+90)<3.5 and f.count>=15 and f.error<.8:
        d,k,h=min((math.hypot(f.x-x,f.y-y),k,h) for x,y,k,h in _VIEWS)
        if d<1.8:return k,h
        if 4169<f.x<4176.5 and 809<f.y<814.5:return _VIEWS[1][2:]


def bars_visible(c,f):
    pose=_pose(f)
    if not pose:return None
    data=_read(*pose,131072)
    if not data:return None
    ref=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
    from ash_flow import locator
    previous=old=None
    for i in range(4):
        if i:c.sleep(.18)
        a=c.grab()
        if previous is not None and np.array_equal(previous[:965],a[:965]):return None
        previous=a
        try:now=locator().fix(a)
        except Stop:return None
        if _pose(now)!=pose or now.distance(f)>1:return None
        hit=_bars(a,ref)
        if old and hit:
            p,q=old[0],hit[0]
            if len(p)==len(q) and all(math.dist(p[j:j+2],q[j:j+2])<=4 for j in range(0,len(p),2)):
                return [round(old[1],3),round(hit[1],3)]
        old=hit
    return None


def near_panel(f,goal):
    if math.hypot(f.x-goal.x,f.y-goal.y)>12:return False
    return any(crossing(row,f,goal,near=True) for row in index().values())


def barrier(c,f,goal,*,stalled=False):
    near=math.hypot(f.x-goal.x,f.y-goal.y)<=12
    reliable=f.count>=12 and f.error<=.95
    if not reliable and not near:return None
    entries=index()
    hits=[key for key,row in entries.items() if crossing(row,f,goal,near=near)]
    if not hits or (len(hits)>1 and not near):return None
    key=hits[0]
    scores=bars_visible(c,f) if reliable and len(hits)==1 and key=='SP3555' else None
    if not scores and not stalled and not near:return None
    evidence='两帧门栏匹配' if scores else '门洞方向位移不足' if stalled else '隔门相邻，通行状态未核实'
    # Unresolved overlaps must not redirect the player around a guessed first gate.
    center=entries[key]['points']['gate'][:2] if len(hits)==1 else None
    return dict(id=key if len(hits)==1 else '多处门洞',at=[f.x,f.y],center=center,
                evidence=evidence,scores=scores,passage_verified=False,solved=False)


def reason(hit):
    return f"{hit['id']} {hit['evidence']}，先核实电门，已停止向门内走位"


def survey(c,m):
    """Read the local door and nearby bearings only. Never estimate aiming offsets from a gate frame."""
    from ash_flow import reliable
    row=describe(m)
    if not row:raise Stop('缺少同版电门空间资料，未操作')
    snapshots=[]
    def retain(fix,a):
        snapshots.append(a.copy())
    f=reliable(c,on_fix=retain)
    if f.count<13 or f.error>.85 or f.distance(m)>45:raise Stop('电门距离过远或定位不稳')
    scores=bars_visible(c,f) if m.id=='SP3555' else None
    g=reliable(c,f,on_fix=retain)
    if (g.count<13 or g.error>.85 or g.distance(f)>1 or g.distance(m)>45
            or abs((g.angle-f.angle+180)%360-180)>2):
        raise Stop('再次定位时角色或视角发生变化')
    hints={}
    for name,(x,y,z) in row['points'].items():
        gap=math.hypot(x-g.x,y-g.y)
        yaw=math.degrees(math.atan2(y-g.y,x-g.x))-(g.angle-90)
        hints[name]=dict(map_pixels=round(gap,2),
                         turn_degrees=round((yaw+180)%360-180,1) if gap>=2 else None)
    from npc_lanes import streets
    from special_approach import street_review,rail_views
    entries=street_review(m,g,closed=bool(scores),gate_digest=_INDEX,instance=row['instance'])
    import hook_map
    prompt=hook_map.observe(*snapshots,f,g) if len(snapshots)==2 else None
    views=rail_views(entries,g,gate_digest=_INDEX,instance=row['instance'])
    # Turning to look at a rail takes the gate out of view. Keep the geometry only
    # at a reviewed origin. No previous door evidence is carried across surveys.
    for view in views:
        tol=.20 if view['source']=='street' else .75
        at_origin=all(math.hypot(p.x-view['origin'][0],p.y-view['origin'][1])<=tol
                      and p.count>=15 and p.error<=.8 for p in (f,g))
        view.update(at_origin=at_origin,turn_degrees=round(hook_map.bearing(g,view['target']),1) if at_origin else None)
    return dict(id=m.id,mode='street',gate_layout=row,at=[g.x,g.y],angle=g.angle,
                upper_hints=entries,nearby_streets=streets(g),
                rail_views=[v for v in views if scores or v['at_origin']],hook_prompt=prompt,
                bars_matched=bool(scores),scores=scores,hints=hints,passage_verified=False,
                moves=0,solved=False,interacted=False,aligned=None,offset=None)
