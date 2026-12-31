"""Closed-loop street following with slow probes for unresolved pavement geometry."""
import math
import numpy as np
import city_routes as city
import grid_scout as scout
import grid_lane as lane
import city_bypass as bypass
from growth import ensure
from client import Stop

_TIMES=(.06,.10,.14,.18,.23,.31,.42,.56,.75,.94)
_DIRECTION=np.repeat(np.arange(8),len(_TIMES))
_SECONDS=np.tile(_TIMES,8)


class NoStride(Stop):
    """All usable movement candidates met a mapped obstacle."""


class Track:
    def __init__(self,line):
        self.clearance=None
        self.fixtures=city.obstacles()
        self.exit_surface=None
        self.trial_entry=self.trial_exit=False
        self.bypass=bypass.bind(line)
        points=[line[0]]
        for a,b in zip(line,line[1:]):
            d=math.dist(a[:2],b[:2])
            count=max(1,math.ceil(d/1.15))
            for i in range(1,count+1):
                points.append([*(x+(y-x)*i/count for x,y in zip(a[:3],b[:3])),b[3]])
        self.p=np.asarray(points,float)
        self.arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(self.p[:,:2],axis=0),axis=1))]
        self.cursor=0.

    def locate(self,f):
        a,b=np.searchsorted(self.arc,[max(0,self.cursor-5),self.cursor+29])
        if self.trial_entry or self.trial_exit:
            # Limit lookahead only after the previous pulse was speed limited.
            # A full street pulse may legitimately travel much farther than 7.
            lo,hi=np.searchsorted(self.arc,[self.cursor+.01,self.cursor+22.])
            nearby=self.p[lo:hi,3]
            if (self.trial_entry and 4 in nearby) or (self.trial_exit and 6 in nearby):
                b=self.arc.searchsorted(self.cursor+7.)
        region=self.p[a:b]
        distances=np.hypot(region[:,0]-f.x,region[:,1]-f.y)
        i=int(np.argmin(distances))
        ensure(distances[i]<=6.5,'偏离街道轨迹，需重新选路')
        self.cursor=float(self.arc[a+i])
        return int(a+i),float(distances[i])

    def step(self,f,walls,local,speed):
        i,drift=self.locate(f)
        here=np.array([f.x,f.y])
        end=self.p[-1,:2]
        if self.arc[-1]-self.cursor<4 and math.dist(here,end)<=1.14:return
        a,b=np.searchsorted(self.arc,[max(0,self.cursor-2.5),self.cursor+27.])
        q=self.p[a:b]
        s=self.arc[a:b]
        j=np.searchsorted(s,self.cursor+7.)
        close=[]
        if self.fixtures:
            low,high=q[:,2].min(),q[:,2].max()
            close=[w for w in self.fixtures if abs(w['x']-f.x)<28+w['radius']
                   and abs(w['y']-f.y)<28+w['radius'] and city.overlaps(w,low,high)]
            if close:walls=[*walls,*close]
        nearby=()
        if self.clearance is not None:
            heights=q[:max(j,1),2]
            zl,zh=float(heights.min()),float(heights.max())
            nearby=self.clearance.near(f.x,f.y,zl,zh,6.)
        tags=q[max(0,i-a-1):j,3]
        tight=bool(np.any(tags>=2))
        terminal=bool(np.any(tags==4))
        leaving=self.p[i,3]==6 and i+1<len(self.p) and self.p[i+1,3]==6
        if leaving:ensure(self.exit_surface is not None,'缺少从上一个箱子返回街道的地形')
        detouring=self.bypass is not None and self.p[i,3]==bypass.TAG and i+1<len(self.p) and self.p[i+1,3]==bypass.TAG
        # Reduce lateral error before entering the measured map. A long pulse
        # just before a bend can otherwise land outside the supported strip.
        approaching=bool(np.any(q[:,3]==4))
        if self.trial_entry:
            approaching=approaching or 4 in self.p[i:self.arc.searchsorted(self.cursor+44.),3]
        stair=bool(np.any(tags>=7))
        if stair:
            ensure(self.p[i,3]<7 or drift<=1.48,'偏离楼梯中线，暂停跨层')
        approaching=approaching or bool(np.any(q[:,3]>=7))
        slow=approaching or leaving or detouring or bool(np.any(tags==3))
        tight=tight or approaching
        sec=_SECONDS
        # A fast step must not jump across the first point of an uncertain join.
        later=q[:,3]>=2
        if not tight and later.any():
            limit=max(.14,min(.94,(s[np.argmax(later)]-self.cursor-1.2)/21.))
        else:limit=.18 if terminal or slow else .31 if tight else .94
        probing=(terminal and self.trial_entry) or (leaving and self.trial_exit)
        if probing:ensure(drift<=2.,'偏离箱前试探路线')
        if probing or (self.trial_entry and approaching):
            # Only score reachable sections of a switchback, even if the
            # next parallel leg is close in the image.
            reach=np.searchsorted(s,self.cursor+7.)
            q,s=q[:reach],s[:reach]
        if stair or probing or (terminal and self.arc[-1]-self.cursor<9.):limit=.10
        if getattr(self,'brake_steps',0) or close:limit=min(limit,.18)
        elif len(nearby):limit=min(limit,.42)
        use=np.flatnonzero(sec<=min(limit,getattr(self,'max_pulse',.94)))
        angles=np.radians(f.angle+45*_DIRECTION[use])
        vectors=np.column_stack((np.sin(angles),-np.cos(angles)))
        span=sec[use,None]*np.array([5.,10.,speed,19.,21.])
        # With the field runner a short key tap still completes a stride.
        # Retain the slow hypothesis for a blocked start and check the full
        # swept footprint, including the coast, on ordinary streets.
        rolling=getattr(self,'street_stride',False) and not tight and not slow
        if rolling:
            span=np.maximum(span,[0.,2.,4.8,5.5,6.1])
        test=here+vectors[:,None,:]*span[:,:,None]
        diff=test[:,:,None,:]-q[None,None,:,:2]
        dist=diff[:,:,:,0]**2+diff[:,:,:,1]**2
        nearest=dist.argmin(2)
        miss=np.sqrt(np.take_along_axis(dist,nearest[:,:,None],axis=2)[:,:,0])
        gain=s[nearest]-self.cursor
        gap=miss.max(1)
        limit_drift=1.35 if detouring or leaving else 1.65 if terminal else 2.3 if slow else 2.9 if tight else 4.6
        maximum=max(limit_drift,drift+.16)
        progress=gain[:,2]+.8*(drift-miss[:,2])
        score=progress-.51*gap-.42*miss[:,2]-.24*np.maximum(0,gain[:,4]-gain[:,2])
        if rolling:score-=.2*np.maximum(0.,.18-sec[use])
        if self.arc[-1]-self.cursor<5.5:
            progress=np.linalg.norm(end-here)-np.linalg.norm(test[:,2]-end,axis=1)
            score=progress-.4*np.linalg.norm(test[:,4]-end,axis=1)
        valid=(gap<=maximum)&(progress>.09)&(gain.min(1)>=-1.5)
        if drift>limit_drift:valid&=miss[:,2]<drift-.18
        if stair:
            # Fit the swept pulse inside the sampled 110-unit half-width,
            # allowing 42 for the body and margin for discrete samples.
            valid&=gap<=1.38
        denied=False
        for k in np.argsort(-score,kind='stable'):
            if not valid[k]:continue
            ix=int(use[k]);dest=test[k,-1]
            if stair:
                tip=dest+vectors[k]*.40
                if np.min(np.sum((q[:,:2]-tip)**2,axis=1))>1.38**2:continue
            if city.blocked(here,dest,walls,margin=.48):continue
            if self.clearance is not None:
                tip=dest+vectors[k]*.40
                section=q[:max(j,1)]
                checks=nearby
                if sec[ix]>.18 or rolling:
                    # Check the full fast stride, even when both endpoints are clear.
                    section=q[:s.searchsorted(self.cursor+span[k,-1]+2.)]
                    z=section[:,2]
                    checks=self.clearance.near(f.x,f.y,z.min(),z.max(),span[k,-1]+1.6)
                if len(checks) and not self.clearance.allows(checks,here,tip,section):
                    if not (rolling and sec[ix]<=.18 and drift<=2.3 and
                            getattr(self.clearance,'outward',lambda *_:False)(checks,here,tip,section) is True):
                        denied=True
                        continue
            if detouring:
                tip=dest+vectors[k]*.40
                if city.blocked(here,tip,walls,margin=.48):continue
                if not lane.clear(self.bypass,self.bypass.feet,*here,*tip):continue
            if leaving:
                source,source_feet,_=self.exit_surface
                tip=dest+vectors[k]*.40 if self.trial_exit else dest
                if self.trial_exit and city.blocked(here,tip,walls,margin=.48):continue
                if not lane.clear(source,source_feet,*here,*tip):continue
            if terminal:
                area,feet,_=local
                # Near a box, input release can trail the commanded duration.
                # Include the extra coast in the swept-cell and wall checks.
                tip=dest+vectors[k]*.40
                if city.blocked(here,tip,walls,margin=.48):continue
                if not lane.clear(area,feet,*here,*tip):continue
            return scout.KEYS[int(_DIRECTION[ix])],float(sec[ix]),int(self.p[i,3]),float(self.p[i,2])
        if denied:raise NoStride('街道步幅与立体障碍冲突')
        raise Stop('街道弯道或障碍余量不足')
