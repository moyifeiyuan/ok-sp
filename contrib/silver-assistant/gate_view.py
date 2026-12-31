"""Offline recognition and bounded horizontal camera feedback for a calibrated electric gate."""
import math
from dataclasses import dataclass
from client import Stop,cv2,np
from atlas_store import DATA,REV,progress
from vision import Page,words,exploring,same_spot

GATE='SP3555'
# Reference coordinates in the locally cached 1280x720 view. Never used as screen input.
OBJECTS={
    'lamp':((767,481,885,616),(825,550),(787,500,862,591)),
    'pad':((560,293,692,382),(620,342),(587,314,662,361)),
}
def require(ok,msg):
    if not ok:raise Stop(msg)

def validate(m):
    require(m.id==GATE and m.item=='explore_doorlock' and m.walkable,'仅支持已标定的临河区电门 SP3555')

def local_image():
    raise Stop('新底图的 SP3555 尚无本机标定，未发出抓取或镜头输入')

@dataclass(frozen=True)
class Hit:
    point:tuple
    votes:int
    similarity:float

def normalized(a):
    require(isinstance(a,np.ndarray) and a.dtype==np.uint8 and a.shape in ((1080,1920,3),(720,1280,3)),'电门画面尺寸错误')
    a=cv2.resize(a,(1280,720),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)

class Detector:
    def __init__(self,reference):
        self.ref=normalized(reference)
        self.sift=cv2.SIFT_create(contrastThreshold=.028)
        self.parts={}
        for name,((x,y,r,b),_,_) in OBJECTS.items():
            keys,desc=self.sift.detectAndCompute(self.ref[y:b,x:r],None)
            require(desc is not None and len(keys)>=12,'电门参考图纹理不足')
            self.parts[name]=(np.array([k.pt for k in keys],np.float32)+[x,y],desc)
    def scan(self,a):
        gray=normalized(a)
        mask=np.zeros_like(gray)
        mask[82:635,145:1135]=255
        mask[:165,:220]=0
        keys,desc=self.sift.detectAndCompute(gray,mask)
        if desc is None or len(desc)<15:return {}
        matcher=cv2.BFMatcher()
        hits={}
        for name,(pts,ref) in self.parts.items():
            matches=[a for a,b in matcher.knnMatch(ref,desc,k=2) if a.distance<.73*b.distance]
            unique={m.trainIdx:m for m in sorted(matches,key=lambda t:-t.distance)}
            if len(unique)<9:continue
            src=np.array([pts[m.queryIdx] for m in unique.values()],np.float32)
            dst=np.array([keys[k].pt for k in unique],np.float32)
            mat,good=cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=3,maxIters=1200)
            if mat is None or not np.isfinite(mat).all() or good.sum()<max(9,len(src)*.6):continue
            hull=cv2.convexHull(src[good.ravel().astype(bool)])
            _,center,(x,y,r,b)=OBJECTS[name]
            if cv2.contourArea(hull)<360 or cv2.pointPolygonTest(hull,center,True)<-10:continue
            if not .62<=np.linalg.norm(mat[:,0])<=2.8 or abs(math.degrees(math.atan2(mat[1,0],mat[0,0])))>20:continue
            corners=np.array([[x,y,1],[x,b,1],[r,b,1],[r,y,1]])@mat.T
            if not np.all((corners>=[145,82])&(corners<[1135,635])):continue
            crop_transform=mat.copy()
            crop_transform[:,2]+=mat[:,:2]@[x,y]
            patch=cv2.warpAffine(gray,crop_transform,(r-x,b-y),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            if patch.std()<10:continue
            conf=float(cv2.matchTemplate(patch,self.ref[y:b,x:r],cv2.TM_CCOEFF_NORMED)[0,0])
            if not .68<=conf<=1.0001:continue
            p=(mat@[center[0],center[1],1])*1.5
            hits[name]=Hit(tuple(int(round(v)) for v in p),int(good.sum()),round(conf,3))
        return hits

def pair(one,two):
    for key,label in [('lamp','发光装置'),('pad','底座')]:
        require(key in one and key in two,'未在两帧中认清'+label)
        require(math.dist(one[key].point,two[key].point)<=6,'电门画面不稳定')
    x,y=two['lamp'].point
    u,v=two['pad'].point
    require(x-u>=55 and y-v>=45 and 100<=math.hypot(x-u,y-v)<=870,'装置和底座的相对位置异常')
    return dict(lamp=[x,y],pad=[u,v],offset=[x-960,y-540],
                confidence={k:t.similarity for k,t in two.items()},aligned=abs(x-960)<=32 and abs(y-540)<=55)

def inspect_frame(a):
    require(exploring(a),'需要稳定的地面探索界面')
    page=Page(words(a,(510,276,1500,783),1.15))
    page.guard()
    require(not page.any('确认','钥匙','花费','使用','交谈','是否','领取','消耗','开启宝箱','购买','支付','点击','退出','拾取'),'发现其他交互，不调整镜头')

def observe(c,m,detector):
    from ash_flow import reliable
    validate(m)
    pos=reliable(c)
    require(pos.distance(m)<=26,'与 SP3555 相距过远，未操作')
    a=c.grab()
    inspect_frame(a)
    first=detector.scan(a)
    c.sleep(.14)
    b=c.grab()
    inspect_frame(b)
    second=detector.scan(b)
    result=pair(first,second)
    now=reliable(c,pos)
    require(now.distance(pos)<2.5 and now.distance(m)<=26,'角色已移动，取消对准')
    result['distance']=round(now.distance(m),2)
    return result,b

def check_fresh(c,b,result):
    fresh=c.grab()
    require(exploring(fresh) and all(same_spot(b,fresh,result[k],31,22) for k in ('lamp','pad')),
            '发送前目标外观已变化，停止对准')

def run(c,m,control=False):
    validate(m)
    if control:require(progress().get(m.id) not in ('已确认','操作待定','待核验'),'该点已处理或待核验')
    if not control:
        from gate_route import describe,survey
        if describe(m):return survey(c,m)
    detector=Detector(local_image())
    old=None
    for step in range(4):
        result,b=observe(c,m,detector)
        result.update(id=m.id,moves=step,solved=False)
        dx,dy=result['offset']
        if not control or result['aligned']:return result
        require(progress().get(m.id) not in ('已确认','操作待定','待核验'),'该点已处理或待核验')
        require(abs(dy)<=55,'发光装置有垂直偏差，未进行水平试探')
        require(abs(dx)<=460,'目标过于靠近视野边界')
        if old is not None:
            require(abs(dx)<abs(old)-5 and old*dx>0,'镜头无响应、发生过冲或未接近目标，停止继续调整')
        require(step<3,'已达到三次微调上限')
        check_fresh(c,b,result)
        c.guard_pointer()
        amount=int(math.copysign(min(76,max(16,abs(dx)*.22)),dx))
        c.swivel(amount)
        c.hold(.48)
        old=dx
