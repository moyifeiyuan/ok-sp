"""Local height and obstacle checks for a proposed transfer. No input primitives."""
import hashlib
import math
from functools import lru_cache
from io import BytesIO

import cv2
import numpy as np

import atlas_store as st
import grid_carry as carry
import grid_lane as lane

FILE='grid-transfer-v1.npz'
DIGEST='cb51d607e4445b226d3372c7028ab08a057a050cc6306d69a000fd7d999f9e3f'
C=60
PITCH=.512
HIGH=34098.72
LOW=33185.49
GRID=np.moveaxis(np.indices((2*C+1,)*2),0,-1)-C
NAMES=('core','pedestal','seated','chest_frame','light')


def cells(point):
    return tuple(np.rint(point).astype(int)+C)


def distance(q):
    return np.hypot(GRID[:,:,0]-q[0],GRID[:,:,1]-q[1])


def inset(mask,margin):
    return cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)>margin


def altitude(t,peak):
    return HIGH+peak-(math.sqrt(peak)-t*(math.sqrt(peak)+math.sqrt(peak+HIGH-LOW)))**2


def rail_margin(start,end,peak):
    # Continuous fence 23474 is thinner than the raster. Its outward-rounded
    # x+y bounds in cm are [-103,-77], top at +99. Project a 52 cm body disc
    # onto the same axis. The concave arc is lowest at one of the endpoints.
    a,b=20*sum(start),20*sum(end)
    radius=52*math.sqrt(2)
    if not a>-77+radius or not b<-103-radius:return -math.inf
    return min(altitude((a-x)/(a-b),peak) for x in (-77+radius,-103-radius))-HIGH-99


def arc(spans,start,end,peak,drop):
    # Continuous horizontal swept cylinder, not isolated centre samples.
    # Body radius 42 cm, margin 10 cm, plus half a raster diagonal.
    if not 0<=peak<=165 or np.max(np.abs([start,end]))>C-4:return False
    v=np.subtract(end,start)
    length=float(v@v)
    if length==0:return False
    delta=spans[:,:2]-start
    t=(delta@v)/length
    radius=(42+10)/20+math.sqrt(.5)
    chord=radius**2-np.sum((delta-t[:,None]*v)**2,axis=1)
    ix=(chord>=0)
    reach=np.sqrt(chord[ix]/length)
    left=np.maximum(0,t[ix]-reach)
    right=np.minimum(1,t[ix]+reach)
    top=math.sqrt(peak)/(math.sqrt(peak)+math.sqrt(peak+HIGH-LOW))
    feet=np.minimum(altitude(left,peak),altitude(right,peak))
    head=altitude(np.clip(top,left,right),peak)+175
    lo,hi=spans[ix,2:].T
    if np.any((left<=right)&(head>=lo)&(feet<hi-.01)):return False
    # The core is at rest below. Intersect the wider exclusion cylinder.
    r=np.subtract(drop,start)
    t=float(r@v)/length
    chord=((42+57+10)/20+math.sqrt(.5))**2-float((r-t*v)@(r-t*v))
    if chord>=0:
        reach=math.sqrt(chord/length)
        if t+reach>=0 and t-reach<=1 and altitude(min(t+reach,1.),peak)<LOW+124:return False
    return True

@lru_cache(maxsize=2)
def terrain(p,key,digest,rev,deck):
    if p.resolve()!=p or not 0<key[0]<32768:return
    with p.open('rb') as fp:raw=fp.read(32769)
    if hashlib.sha256(raw).hexdigest()!=digest:return
    with np.load(BytesIO(raw),allow_pickle=False) as db:
        if str(db['rev'])!=rev or str(db['deck'])!=deck:return
        return {k:db[k] for k in ('config','upper','lower','spans','seeds')}


def vector(degrees):
    return np.asarray(lane.direction(degrees))


def ray(v,length):
    return np.unique(np.rint(np.arange(0,length+1,5)[:,None]*v/20).astype(int),axis=0)


def path(h,walk,begin,end):
    goals=end if end.shape==walk.shape else distance(end)<.1
    nodes=carry.connect(h,walk,distance(begin)<.1,goals,np.zeros_like(walk))
    if nodes:return (np.asarray(nodes)-C).tolist()


class Site:
    def __init__(self,db,walls):
        self.spans=db['spans']
        self.origin=db['config'][0,:2]
        self.seat,self.box,self.light=(db['config'][2:,:2]-self.origin)/PITCH
        self.seeds=db['seeds']
        self.open=np.ones_like(db['upper'])
        for w in walls:
            r=float(w.get('radius',11))
            q=np.array([w['x'],w['y']],float)
            if not np.isfinite(q).all() or not math.isfinite(r) or r<0:raise ValueError
            self.open&=distance((q-self.origin)/PITCH)>1+r/PITCH
        self.upper=db['upper']&self.open
        self.h=db['lower']
        self.floor=inset(self.h>=0,1.4)&self.open&(distance(self.seat)>5.1)&(distance(self.box)>6.3)&(distance(self.light)>3.5)
        self.masks={}

    def free(self,z1,z2):
        if (z1,z2) not in self.masks:
            s=self.spans
            q=s[(s[:,2]<=z2)&(s[:,3]>=z1),:2].astype(int)+C
            empty=self.open.copy()
            empty[tuple(q.T)]=False
            empty[:1]=empty[-1:]=empty[:,:1]=empty[:,-1:]=False
            self.masks[z1,z2]=inset(empty,4.05)
        return self.masks[z1,z2]

    def first(self,seed,forward,right,pose=None):
        yaw,lift,offset,extension,stop,x,y,i,j,gap=map(int,seed)
        # Vertical clearance against thin hulls omitted by the 20 cm raster.
        # Only the supporting floor is excluded. Bound is capped at 100 cm.
        if gap<85:return
        if pose is not None:yaw=pose[2]
        pivot=np.array([x,y])
        drop=np.array([i,j])
        if not self.upper[cells(pivot)] or not self.floor[cells(drop)]:return
        if self.h[cells(drop)]!=0 or not self.free(LOW+26,HIGH+lift+57)[cells(drop)]:return
        if np.linalg.norm(pivot+vector(stop)*extension/20-drop)>.001:return
        clear=self.free(HIGH+lift-57,HIGH+lift+57)
        v=vector(yaw)
        start=np.rint(((4.2-forward)*v-right*np.array([-v[1],v[0]]))/PITCH).astype(int)
        if pose is not None:
            real=(np.array(pose[:2])-self.origin)/PITCH
            if np.linalg.norm(real-start)>2:return
            start=np.rint(real).astype(int)
        walk=self.upper.copy()
        for d in ray(v,offset):walk&=carry.shift(clear,*d)
        if not walk[cells(start)]:return
        snap=np.rint(np.linspace([0,0],start+v*offset/20,32)).astype(int)
        initial_clear=bool(clear[tuple((snap+C).T)].all())
        sweep=np.array([vector(deg) for deg in np.linspace(yaw,stop,math.ceil(stop-yaw)+1)])
        offsets=np.rint(sweep[:,None,:]*np.arange(0,offset+1,5)[None,:,None]/20).astype(int)
        q=np.vstack([offsets.reshape(-1,2),ray(vector(stop),extension)])+pivot+C
        if q.min()<0 or q.max()>2*C or not clear[tuple(q.T)].all():return
        outbound=path(np.zeros_like(self.h),walk,start,pivot)
        if outbound:return dict(yaw=yaw,lift_cm=lift,hold_cm=offset,extend_cm=extension,release_yaw=stop,
                                pickup_clear=initial_clear,shaft_min_cm=gap,upper=outbound,drop=drop.tolist())

    def land(self,first):
        import grid_launch as launch
        if first['release_yaw']!=-90:return
        drop=np.array(first['drop'])
        walk=self.floor&(distance(drop)>6.2)
        peaks=launch.PEAKS
        for start,span,error in launch.PROFILES:
            tube=launch.contains(GRID,self,walk,start,span,error,drop,altitude,HIGH,LOW)
            if not tube:continue
            # With a west-facing view WD is north-west. The staging route
            # ends before the straight run, so its final turn is on the deck.
            anchor=np.add(start,3)
            staging=path(np.zeros_like(self.h),self.upper,first['upper'][-1],anchor)
            if not staging:continue
            takeoff=staging+[(anchor-k).tolist() for k in range(1,4)]
            tube['runup_index']=len(staging)-1
            end=np.rint(start+vector(tube['heading'])*span/20).astype(int)
            landings=end+np.array([[0,0],[1,1],[-1,-1],[1,-1],[-1,1]])
            if not all(walk[cells(q)] and self.h[cells(q)]==0 for q in landings):continue
            if not all(path(self.h,walk,q,end) for q in landings[1:]):continue
            margin=min(rail_margin(start,q,z) for q in landings for z in peaks)
            if margin<10 or not all(arc(self.spans,start,q,z,drop) for q in landings for z in peaks):continue
            return dict(takeoff=takeoff,landing=end.tolist(),tested_landings=landings.tolist(),
                        tested_peaks_cm=list(peaks),rail_margin_cm=min(round(float(margin),1),tube['rail_margin_cm']),
                        span_m=span/100,launch=tube)

    def finish(self,first,fall,forward,right):
        drop=np.array(first['drop'])
        lift=first['lift_cm']
        bounds=self.free(LOW+lift-57,LOW+lift+57)
        # The core cannot pass through the locked chest.
        clear=bounds&(distance(self.box)>7)
        walk=self.floor&(distance(drop)>6.2)
        if not clear[cells(drop)]:return

        bearing=math.degrees(math.atan2(float(drop[0]-self.seat[0]),float(self.seat[1]-drop[1])))
        for deviation in range(0,181,2):
            for delta in ((0,) if not deviation else (deviation,-deviation)):
                angle=(round(bearing)+delta+180)%360-180
                v=vector(angle)
                side=np.array([-v[1],v[0]])
                pre=drop-(forward*v+right*side)/PITCH
                post=pre+4.2*v/PITCH
                sweep=np.linspace(pre,post,25)[:,None,:]+np.arange(-1.75,1.76,.5)[None,:,None]*side
                q=np.rint(sweep.reshape(-1,2)).astype(int)+C
                if q.min()<0 or q.max()>2*C or not walk[tuple(q.T)].all():continue
                align=path(self.h,walk,fall['landing'],np.rint(pre))
                if not align:continue
                start=np.rint(post).astype(int)
                hold=first['hold_cm']
                off=np.rint(hold*v/20).astype(int)
                snap=np.rint(np.linspace(drop,start+off,32)).astype(int)+C
                if snap.min()<0 or snap.max()>2*C or not clear[tuple(snap.T)].all():continue
                free=self.floor&(self.h==0)
                for d in ray(v,hold):free&=carry.shift(clear,*d)
                exact=hold*v/20
                goal=self.seat-exact
                route=path(self.h,free,start,distance(goal)<.75)
                if route:
                    return dict(approach=align,regrab_yaw=angle,carry=route,
                                final_core=(route[-1]+exact).tolist(),seat_error_cm=round(math.dist(route[-1]+exact,self.seat)*20,1))

    def solve(self,forward,right,pose=None):
        yaw=pose[2] if pose is not None else -136
        rows=sorted(self.seeds,key=lambda s:(abs(int(s[0])-yaw),abs(int(s[2])-200),int(s[3])))
        checked=set()
        landings={}
        for seed in rows:
            if abs(int(seed[0])-yaw)>2:continue
            first=self.first(seed,forward,right,pose)
            if not first:continue
            key=(tuple(first['upper'][-1]),tuple(first['drop']),first['lift_cm'],first['hold_cm'])
            if key in checked:continue
            checked.add(key)
            if key[:2] not in landings:landings[key[:2]]=self.land(first)
            fall=landings[key[:2]]
            if fall:
                end=self.finish(first,fall,forward,right)
                if end:
                    import grid_launch
                    edges=grid_launch.rejoin(GRID,fall['launch'],fall['takeoff'][-1],fall['landing'],end['approach'])
                    if edges is not None:return {**first,**fall,**end,'rest_steps':edges}

def preview(data,walls,deck,forward,right,*,pin=None,record=None,atlas=None):
    result=dict(inputs=0,verified=False,executable=False,solved=False,available=False)
    try:
        if data['id']!='SP2306' or data['instance']!=11261002:
            return dict(result,reason='未标定该电网')
        p=st.BASE/FILE
        s=p.stat()
        db=terrain(p,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),DIGEST,st.REV,deck)
        if not db or not np.array_equal(db['config'],[data['points'][k] for k in NAMES]):
            return dict(result,reason='地形或目标版本不符')
        pose=None
        if pin is not None:
            if not (pin.get('phase')=='held' and record and record.get('phase')=='已握持核心'
                    and record.get('ticket') and record['ticket']==pin.get('confirmed')
                    and pin.get('source') and record.get('source')==pin['source']
                    and record.get('deck')==deck==pin.get('deck')
                    and record.get('observer')==pin.get('observer') and pin.get('observer')
                    and record.get('hook_source')==pin.get('hook_source') and pin.get('hook_source')
                    and record.get('gripped') is True and record.get('confirmed_frames')==2
                    and record.get('collected') is False and record.get('solved') is False):
                return dict(result,reason='握持记录待核验')
            pose=[*record['position'],record['held_yaw']]
            if len(pose)!=3 or not all(type(v) in (int,float) and math.isfinite(v) for v in pose):
                return dict(result,reason='握持位置或方向缺失')
        site=Site(db,walls)
        plan=site.solve(forward,right,pose)
        if not plan:return dict(result,reason='站位、朝向或通道不满足跨层条件')
        def point(p,z):
            return [*np.round(site.origin+np.asarray(p)*PITCH,4).tolist(),round(z,2)]
        plan['rest_steps']=[[point(p,LOW),point(q,LOW)] for p,q in plan['rest_steps']]
        for k in ('upper','takeoff','tested_landings','approach','carry'):
            z=HIGH if k in ('upper','takeoff') else LOW
            plan[k]=[point(q,z+max(0,int(site.h[cells(q)]))/100 if k=='approach' else z) for q in plan[k]]
        for k in ('drop','landing','final_core'):
            plan[k]=point(plan[k],LOW+(plan['lift_cm'] if k=='final_core' else 0))
        if atlas is not None:
            import grid_podium
            result['post_shield']=grid_podium.preview(atlas,site,data,plan)
        return dict(result,available=True,origin='握持回执' if pose else '假设已握持',
                    coordinates='底图像素 XY，世界高度 Z 厘米。落点为地面，末端为持物中心。',
                    scope='仅静态规划。首次抓起、持物转向和伸距、下落轨迹、再次抓取和底座吸附均待实测。',
                    route=plan)
    except (OSError,TypeError,KeyError,ValueError,OverflowError,IndexError,AttributeError):
        return dict(result,reason='地形、握持方向或障碍数据不可用')
