"""Post-shield observation on the surveyed SP2306 metal plinth. No interaction."""
import numpy as np
from atlas_cv import Fix
import grid_carry as carry
import grid_chain as chain
import grid_lane as lane
import grid_platform as platform
import grid_transfer as gt
from client import Stop
from growth import ensure


def surface(site):
    # Only the two coincident cage-base meshes on this surveyed stone plane.
    # Any wire, step or wall within body clearance excludes that cell.
    spans=site.spans
    def raster(mask):
        out=np.zeros_like(site.upper,dtype=np.int16)
        np.add.at(out,tuple((spans[mask,:2].astype(int)+gt.C).T),1)
        return out
    flat=(spans[:,2]==33185.49)&(spans[:,3]==33185.49)
    cap=(spans[:,2]==33182.43)&(spans[:,3]==33225.39)
    base=raster(cap)
    ensure(np.count_nonzero(base)==246 and np.all(base[base>0]==2),'金属箱台边界不符')
    invalid=raster(~(flat|cap)&(spans[:,3]>gt.LOW)&(spans[:,2]<gt.LOW+215))
    h=np.where(base==2,3990,0).astype(np.int16)
    clear=(raster(flat)>0)&(invalid==0)&(gt.distance(site.box)<35)
    h[~gt.inset(clear,3.5)|~site.open]=-1
    return h


class Podium(platform.Approach):
    @staticmethod
    def edge(z,t):
        return (z==0 and t==3990) or (z==3990 and t==0)

    def __init__(self,site,box,others):
        h=surface(site)
        mask=h>=0
        a=self.a=carry.Chart(h,mask,mask,np.zeros_like(mask),site.origin,gt.C,11261002,gt.PITCH)
        self.box=box
        self.others=others
        self.valid=mask&~a.spot((box.x,box.y),2.03)&~a.spot(site.origin+site.seat*gt.PITCH,3.05)
        for other in others:self.valid&=~a.spot((other.x,other.y),2.1)
        self.safe=gt.inset(self.valid,1.4)
        self.base=(h==3990)&a.spot((box.x,box.y),3.95)&self.safe
        for other in others:self.base&=~a.spot((other.x,other.y),11.5)

    def face(self,yaw):
        dx,dy=lane.direction(yaw)
        self.goal=self.base&((self.box.x-self.a.x)*dx+(self.box.y-self.a.y)*dy>=2.6)

    def observe(self,f):
        q=lane.cell(self.a,f.x,f.y)
        dx,dy=lane.direction(f.angle)
        return (lane.inside(self.a,q) and self.safe[q] and self.a.h[q]==3990 and 2.03<self.box.dist(f.x,f.y)<=3.95
                and dx*(self.box.x-f.x)+dy*(self.box.y-f.y)>=2.3
                and all(b.dist(f.x,f.y)>11 for b in self.others))

    def choose(self,start,facing):
        picks=[]
        for yaw in range(-180,180,15):
            self.face(yaw)
            if not self.goal.any():continue
            try:path=self.route(Fix(*start,yaw,1.37,24,.2))
            except Stop:continue
            idx=[lane.cell(self.a,*p) for p in path]
            if sum(self.a.h[a]!=self.a.h[b] for a,b in zip(idx,idx[1:]))!=1:continue
            picks.append((len(path),-int(self.goal.sum()),lane.delta(yaw,facing),yaw,path))
        ensure(picks,'未找到能避开邻箱的观察点')
        *_,yaw,path=min(picks)
        self.face(yaw)
        return yaw,path

    def step(self,f,path):
        if self.observe(f):return
        if len(path)>1 and self.box.dist(f.x,f.y)>4.5:return super().step(f,path)
        from dataclasses import replace
        best=None
        for i,key in enumerate(platform.scout.KEYS):
            u,v=lane.direction(f.angle+45*i)
            for sec in (.04,.055,.075,.1):
                samples=[replace(f,x=f.x+u*sec*s,y=f.y+v*sec*s) for s in (10,13,16,19,21)]
                if not all(self.observe(g) for g in samples):continue
                end=samples[-1]
                if not all(lane.clear(self.a,self.valid,f.x-v*r,f.y+u*r,end.x-v*r,end.y+u*r,
                                      step_ok=self.edge) for r in (-.28,0,.28)):continue
                score=max(abs(self.box.dist(g.x,g.y)-3.35) for g in samples)
                if best is None or score<best[0]:best=score,key,sec
        if best:return best[1:]
        return super().step(f,path)

def preview(at,site,data,plan):
    import atlas_store as st
    result=dict(available=False,inputs=0,verified=False,executable=False,auto_open=False)
    try:
        binding=chain.binding(at,at.db.get(data['id']))
        ensure(binding,'奖励箱关联缺失')
        box,layout,link=binding
        ensure(box.id=='SP3844' and layout==data and link==11261002 and box.z==33225,
               '高台箱位或实例不符')
        ensure(not st.progress().get(box.id),'已有箱子进度，需核对记录')
        others=[b for b in at.db.values() if b.kind=='宝箱' and b.floor==box.floor and b.id!=box.id
                and b.dist(box.x,box.y)<=18]
        app=Podium(site,box,others)
        start=plan['carry'][-1][:2]
        yaw,path=app.choose(start,plan['regrab_yaw'])
        nodes=[]
        for x,y in path:
            h=app.a.h[lane.cell(app.a,x,y)]
            nodes.append([round(x,4),round(y,4),round(gt.LOW+int(h)/100,2)])
        ensure(nodes[0]==plan['carry'][-1] and app.observe(Fix(*nodes[-1][:2],yaw,1.37,24,.2)),
               '箱前末段未对准')
        return dict(result,available=True,chest=box.id,neighbors=sorted(q.id for q in others),
                    path=nodes,yaw=yaw,step_cm=39.9,distance_px=round(box.dist(*path[-1]),2),
                    scope='假设已确认核心入座、屏障消失并转向。箱台边沿和邻箱提示待实测，禁止据此开箱。')
    except Stop as exc:return dict(result,reason=str(exc))
