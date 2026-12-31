"""Test a horizontal movement against static convex shapes at street elevation."""
from functools import lru_cache
from io import BytesIO
import hashlib,math
import numpy as np
import atlas_store as st
import city_routes as city
from growth import ensure
from client import Stop

LINK_FILE='solid-links-v1.npz'
LINK_HASH='61a3b09f87fe48bd761b85db7cabcea325ba14f351d608c2256957f0bc47f4fa'
FULL_FILE='streets-full-v1.npz'
FULL_HASH='1411634a6968117f3c76a22ec7e5375ddf44ede3937c9932e874ab2966c31133'
FILE='street-clearance-v1.npz'
HASH='bf16deb85b128b184275b8b636a33544221f3004d048d39c33e62fa350c69305'


class Field:
    def __init__(self,box,offset,planes):
        ensure(box.ndim==2 and box.shape[1]==6 and 1<=len(box)<=300000 and
               planes.ndim==2 and planes.shape[1]==4 and len(planes)<=5000000 and
               offset.dtype.kind=='i' and offset.shape==(len(box)+1,) and offset[0]==0
               and offset[-1]==len(planes) and np.all(np.diff(offset)>=4)
               and np.isfinite(box).all() and np.isfinite(planes).all()
               and np.max(np.abs(box))<1e7 and np.all(box[:,:3]<=box[:,3:]),'街道碰撞范围异常')
        self.lo=box[:,:3].T.copy()
        self.hi=box[:,3:].T.copy()
        self.planes=tuple(planes[i:j] for i,j in zip(offset,offset[1:]))

        self.tiles=None
        if len(box)>4096:self.index()

    def index(self):
        # Expand tile membership once by the longest pilot query. Boundary
        # points are included on both sides. Larger queries use the full set.
        lo=np.floor((self.lo[:2]-24.)/32.).astype(np.int64)
        hi=np.floor((self.hi[:2]+24.)/32.).astype(np.int64)
        nx,ny=hi-lo+1
        count=nx*ny
        wide=count>64
        self.large=np.flatnonzero(wide)
        count[wide]=0
        ensure(count.sum()<=4800000,'街道碰撞索引过大')
        idx=np.repeat(np.arange(len(nx),dtype=np.int32),count)
        delta=np.arange(len(idx),dtype=np.int32)-(np.cumsum(count,dtype=np.int32)-count.astype(np.int32))[idx]
        tx=lo[0,idx]+delta%nx[idx]
        ty=lo[1,idx]+delta//nx[idx]
        key=tx*1000000+ty
        order=np.argsort(key,kind='stable')
        keys,starts=np.unique(key[order],return_index=True)
        ids=idx[order]
        self.tiles={int(k):ids[a:b] for k,a,b in zip(keys,starts,np.r_[starts[1:],len(ids)])}
        self.empty=ids[:0]

    def near(self,x,y,zmin,zmax,span):
        candidates=None
        if self.tiles is not None and span<=24:
            candidates=self.tiles.get(math.floor(x/32)*1000000+math.floor(y/32),self.empty)
            if self.large.size:candidates=np.concatenate((candidates,self.large))
            if not candidates.size:return candidates
            x0,y0,z0=self.lo[:,candidates]
            x1,y1,z1=self.hi[:,candidates]
        else:
            x0,y0,z0=self.lo
            x1,y1,z1=self.hi
        mask=((x0<=x+span)&(x1>=x-span)&(y0<=y+span)&(y1>=y-span)
              &(z0<=zmax+168)&(z1>=zmin+40))
        return np.flatnonzero(mask) if candidates is None else candidates[mask]

    def allows(self,indices,start,end,q):
        # First prove that the full vertical envelope is clear. On a ramp the
        # low end of that envelope can be below the uphill tread. Trace the
        # torso along the local grade only if it is unambiguous and continuous.
        low,high=q[:,2].min(),q[:,2].max()
        if self.clear(indices,start,end,low,high):return True
        if high-low<1. or len(q)<2:return False
        a=q[:-1,:3]
        vector=q[1:,:3]-a
        xy=vector[:,:2]
        lens=np.sum(xy*xy,axis=1)
        points=np.linspace(start,end,1+max(2,math.ceil(math.dist(start,end)/.48)))
        delta=points[:,None,:]-a[None,:,:2]
        t=np.clip(np.sum(delta*xy,axis=2)/np.maximum(1e-9,lens),0.,1.)
        errs=np.sum((delta-t[:,:,None]*xy)**2,axis=2)
        z=a[:,2]+t*vector[:,2]
        best=errs.argmin(axis=1)
        foot=z[np.arange(len(points)),best]
        if (errs.min(axis=1).max()>2.3**2 or np.max(np.abs(np.diff(foot)))>18.
                or np.any((errs<.85**2)&(np.abs(z-foot[:,None])>38.))):return False
        return all(self.clear(indices,u,v,lo,hi,linear=True)
                   for u,v,lo,hi in zip(points,points[1:],foot,foot[1:]))

    def outward(self,indices,start,end,q):
        # The measured centre can be just inside the 42 cm body margin.
        # Require flat NPC pavement, the centre outside the raw bounds,
        # and motion strictly away from a close vertical support plane.
        if not len(q) or q[:,3].any() or np.ptp(q[:,2])>.1:return False
        direction=np.asarray(end)-start
        length=np.linalg.norm(direction)
        if length<1.:return False
        direction=direction/length
        z=float(q[0,2])
        escaped=False
        for i in indices:
            if self.clear([i],start,end,z,z):continue
            if self.clear([i],start,start,z,z):return False
            if not (np.any(start<self.lo[:2,i]) or np.any(start>self.hi[:2,i])):return False
            sides=self.planes[i]
            sides=sides[np.abs(sides[:,2])<1e-8]
            norms=np.linalg.norm(sides[:,:2],axis=1)
            margin=-(sides@np.array([*start,z,1.]))
            if not np.any((norms>0)&(margin>=0)&(margin<=.30*norms)&
                          ((sides[:,:2]@direction)>.52*norms)):return False
            escaped=True
        return escaped and self.clear(indices,start+.7*direction,end,z,z)

    def clear(self,indices,start,end,zmin,zmax,*,linear=False):
        # Half-spaces are in map x/y and centimetres z. Offline expansion
        # includes a 42 cm horizontal radius and the torso between 40 and 168 cm.
        x,y=start
        dx,dy=end[0]-x,end[1]-y
        floor,ceiling=min(zmin,zmax)+40,max(zmin,zmax)+168
        for i in indices:
            # Offset sloping faces may intersect above the actual top edge.
            # Re-clip to the original vertical bounds on each ramp segment.
            if self.hi[2,i]<floor or self.lo[2,i]>ceiling:continue
            p=self.planes[i]
            normal=p[:,2]
            vertical=normal*zmin if linear else np.minimum(normal*zmin,normal*zmax)
            rhs=-(p[:,0]*x+p[:,1]*y+p[:,3]+vertical)
            slope=p[:,0]*dx+p[:,1]*dy
            if linear:slope=slope+normal*(zmax-zmin)
            if np.any((rhs<0)&(rhs<slope)):continue
            up=slope>1e-9
            down=slope< -1e-9
            lo=max(0.,np.max(rhs[down]/slope[down],initial=0.))
            hi=min(1.,np.min(rhs[up]/slope[up],initial=1.))
            if linear and zmax!=zmin:
                enter=(self.lo[2,i]-168-zmin)/(zmax-zmin)
                leave=(self.hi[2,i]-40-zmin)/(zmax-zmin)
                lo=max(lo,min(enter,leave))
                hi=min(hi,max(enter,leave))
            if lo<=hi:return False
        return True


@lru_cache(maxsize=2)
def _load(path,key,digest,network,rev):
    limit=64*1024*1024 if path.name==FULL_FILE else 1048576
    ensure(path.resolve()==path and 0<key[0]<=limit,'街道碰撞文件异常')
    with path.open('rb') as fp:raw=fp.read(limit+1)
    ensure(hashlib.sha256(raw).hexdigest()==digest,'街道碰撞校验失败')
    with np.load(BytesIO(raw),allow_pickle=False) as db:
        ensure(str(db['rev'])==rev and str(db['network'])==network,'街道碰撞版本不符')
        return Field(db['box'],db['offset'],db['planes'])


def installed():
    path=st.BASE/FULL_FILE
    try:
        path.lstat()
    except FileNotFoundError:
        ensure(not (st.BASE/LINK_FILE).exists(),'街道受阻边缺少对应碰撞资料')
        return False
    except OSError as exc:raise Stop('无法检查路网碰撞文件') from exc
    ensure(not path.is_symlink() and path.is_file(),'路网碰撞文件异常')
    return True


@lru_cache(maxsize=1)
def _links(path,key,digest,network,field):
    ensure(path.resolve()==path and 0<key[0]<=65536,'街道受阻边文件异常')
    with path.open('rb') as fp:raw=fp.read(65537)
    ensure(hashlib.sha256(raw).hexdigest()==digest,'街道受阻边校验失败')
    with np.load(BytesIO(raw),allow_pickle=False) as db:
        ensure(str(db['network'])==network and str(db['shapes'])==field,'受阻边与碰撞数据不匹配')
        values=db['idx']
        ensure(values.ndim==1 and values.dtype.kind=='i' and 0<len(values)<=50000 and
               values[0]>=0 and np.all(values[1:]>values[:-1]),'受阻边编号异常')
        return frozenset(values.tolist())


def links():
    if not installed():return frozenset()
    path=st.BASE/LINK_FILE
    try:
        s=path.stat()
        return _links(path,(s.st_size,s.st_mtime_ns,s.st_ctime_ns),LINK_HASH,city.DIGEST,FULL_HASH)
    except (OSError,ValueError,KeyError,RuntimeError) as err:raise Stop('缺少与碰撞资料配套的街道受阻边') from err


def load(full=False):
    path=st.BASE/(FULL_FILE if full else FILE)
    try:
        info=path.stat()
        return _load(path,(info.st_size,info.st_mtime_ns,info.st_ctime_ns),FULL_HASH if full else HASH,city.DIGEST,st.REV)
    except (OSError,ValueError,KeyError,RuntimeError) as err:raise Stop('无法读取街道碰撞数据') from err
