"""Synthetic street entry, batch handoff, patrol and interruption tests."""
from dataclasses import replace
import threading,time
from unittest.mock import patch,Mock
import numpy as np
import silver_api as api
import atlas_store as st
import atlas_job
from atlas_cv import Fix
import city_entry as ce
import city_travel as ct
import collection as co
import material_route as mr
import material_trip as mt
import river_hunt as r
import grid_lane as lane
from client import Stop
from test_map_fixture import MapCase

T='a'*32
U='b'*32
NAME='金枝槲寄生'


class TestEntries(MapCase):
    def setUp(self):
        super().setUp()
        for ident,x,y in [('SP3817',3850,453),('SP2439',4560,559),('SP2446',5017,841)]:
            self.at.db[ident]=replace(self.at.db['BX0101'],id=ident,item='explore_pin',x=x,y=y)
        self.at._materials={k:replace(self.at.db['BX0101'],id=k,x=x,y=y,z=32124,item='material',name=NAME)
                            for k,x,y in [('MT1106001',4883,829),('MT1106016',4915,882)]}
        self.c=Mock(frames=None)
        self.c.walk.side_effect=self.walk
        self.pause=-1
        self.enterContext(patch('chest_run.position',side_effect=lambda *a,**k:self.f))
        self.visible=self.enterContext(patch('prism_task.visible',return_value=False))
        for target,v in [('field_runner.ready',False),('prism_task.profile',{}),('city_routes.panels',[]),
                         ('river_hunt.exploring',True),('chest_routes.failed',[])]:
            self.enterContext(patch(target,return_value=v))
        r.runner.profile().touch()
        self.street(ce.PARK)

    def street(self,kind):
        ref,_,anchor,goal=ce.GATES[kind]
        x,y,z=anchor
        p=np.array([(x-i*6,y,z) for i in range(18,-1,-1)])
        if kind==ce.RIVER:p=np.array([(x,y+i*6,z) for i in range(18,-1,-1)])
        edges=np.array([(i,i+1,0) for i in range(18)])
        self.graph=ce.city.Streets(p,edges,np.arange(len(p)))
        self.enterContext(patch.dict(ce.GATES,{kind:(ref,18,anchor,goal)}))
        self.enterContext(patch('city_routes.network',return_value=self.graph))
        self.f=Fix(float(p[0,0]),float(p[0,1]),0.,1.37,20,.3)
        self.locate()

    def locate(self):
        st.write_json(self.world/'上次定位.json',dict(x=self.f.x,y=self.f.y))

    def walk(self,k,sec):
        x,y=lane.direction(self.f.angle+45*ct.scout.KEYS.index(k))
        self.f=replace(self.f,x=self.f.x+16*x*sec,y=self.f.y+16*y*sec)
        if self.c.walk.call_count==self.pause:raise Stop('F9')

    def run_park(self,ticket=T,travel=True):
        return mr.run(self.c,self.at,NAME,2,ticket,travel=travel)

    def pickup(self,c,at,key,ticket,**kw):
        m=mt.target(at,key)
        self.f=replace(self.f,x=m.x,y=m.y)
        self.assertEqual(co.load(mr.FILE)['active'],key)
        self.assertNotIn('street_leg',co.load(mr.FILE))
        st.write_json(self.world/mt.FILE,dict(phase='入账已核实',target=key,ticket=ticket,name=NAME,
                      verified=True,votes=2,quantity=1,at=time.time()))

    def interrupt(self):
        self.pause=2
        self.assertRaisesRegex(Stop,'F9',self.run_park)
        self.locate()

    def floor_bank(self,z_offset=0):
        return (np.array([[self.f.x+14,self.f.y,self.graph.p[0,2]+z_offset]]),
                np.zeros((1,189,189),np.int16))

    def test_park_stalled_lane_rejoins_via_extra_floor_and_resumes(self):
        # The one-dimensional NPC graph alone is disconnected by the stall.
        bank=self.floor_bank()
        # The straight synthetic graph and flat tile do not model the real park.
        self.enterContext(patch('city_clearance.installed',return_value=False))
        with patch('city_bypass.atlas',return_value=None),patch('city_bypass.supplemental',return_value=bank),\
             patch('city_traffic.sample',return_value={'state':'moving'}) as motion:
            self.pause=5
            self.c.walk.side_effect=lambda k,s:self.walk(k,s) if self.c.walk.call_count>1 else None
            with self.assertRaisesRegex(Stop,'F9'):self.run_park()
            self.assertEqual(motion.call_count,6)
            self.locate()
            preview=mr.preview(self.at,NAME,2,travel=True)['street']
            self.assertEqual(preview['detours'],1)
            self.assertGreater(preview['local_bypass_px'],22)
            self.assertEqual(preview['phase'],'resume')
            with patch.object(mt,'run',side_effect=self.pickup):self.run_park(U)
            d=co.load(mr.FILE)
            self.assertTrue(mr.complete(d,U))
            self.assertEqual(d['street_result']['detours'],1)
            self.c.tap.assert_not_called()

    def test_park_wrong_floor_cannot_connect_disconnected_road(self):
        j=ce.Journey(self.at,ce.PARK,{},'test')
        barrier=[dict(x=self.f.x+12,y=self.f.y,radius=8)]
        with patch('city_bypass.atlas',return_value=None),\
             patch('city_bypass.supplemental',return_value=self.floor_bank(300)):
            with self.assertRaisesRegex(Stop,'连通'):
                ce.plan(self.f,j.data,barrier,height=self.graph.p[0,2])
        self.c.walk.assert_not_called()

    def test_park_old_route_digest_controls_fallback(self):
        j=ce.Journey(self.at,ce.PARK,{},'test')
        d,old,_=ct.start(self.f,j.m,j.data,None)
        d.update(height=float(self.graph.p[0,2]),route=ct.digest(old),walls=[dict(x=10,y=10,radius=8)])
        changed=[p.copy() for p in old]
        changed[1][1]+=1
        def plans(*a,local=True,**kw):return changed if local else old
        with patch.object(ce,'plan',side_effect=plans):
            self.assertEqual(ct.plan(d,j.data)[0],old)
            d['route']='f'*64
            with self.assertRaisesRegex(Stop,'不符'):ct.plan(d,j.data)
        self.c.walk.assert_not_called()

    def test_park_resume_and_receipts(self):
        self.interrupt()
        self.assertEqual(mr.preview(self.at,NAME,2,travel=True)['street']['phase'],'resume')
        with patch.object(mt,'run',side_effect=self.pickup) as visit:
            self.run_park(U)
        d=co.load(mr.FILE)
        self.assertTrue(mr.complete(d,U))
        self.assertEqual([r['target'] for r in d['rows']],list(self.at._materials))
        self.assertEqual(visit.call_count,2)
        self.assertEqual(d['street_result']['steps'],self.c.walk.call_count)
        self.c.tap.assert_not_called()

    def test_park_incomplete_no_receipt(self):
        with patch.object(mt,'run',side_effect=Stop('F9')):
            self.assertRaises(Stop,self.run_park)
        d=co.load(mr.FILE)
        self.assertEqual(d['active'],'MT1106001')
        self.assertNotIn('street_leg',d)
        self.assertFalse(mr.complete(d,T))
        n=self.c.walk.call_count
        with patch.object(mt,'run',side_effect=self.pickup):self.run_park(U)
        self.assertEqual(n,self.c.walk.call_count)

    def test_park_wrong_mode_and_tamper(self):
        self.interrupt()
        self.assertRaises(Stop,self.run_park,U,False)
        d=co.load(mr.FILE)
        d['street_leg']['cursor']+=1
        st.write_json(self.world/(mr.FILE+'.json'),d)
        self.assertRaises(Stop,self.run_park,U)
        self.assertEqual(self.c.walk.call_count,2)

    def test_park_context_cannot_retarget(self):
        self.interrupt()
        d=co.load(mr.FILE)
        d['entry_target']='MT1106016'
        st.write_json(self.world/(mr.FILE+'.json'),d)
        self.assertRaises(Stop,self.run_park,U)
        self.assertEqual(self.c.walk.call_count,2)

    def test_cooldown_no_new_approach(self):
        st.write_json(self.world/'材料入账.json',{k:dict(at=time.time()) for k in self.at._materials})
        self.assertFalse(mr.preview(self.at,NAME,2,travel=True)['choices'])
        self.run_park()
        self.c.walk.assert_not_called()
        self.assertFalse(mr.complete(co.load(mr.FILE),T))

    def test_park_interrupt_at_arrival(self):
        orig=ce.Journey.save
        def save(j,m,d):
            orig(j,m,d)
            if d['phase']=='arrival':raise Stop('F9')
        with patch.object(ce.Journey,'save',save):self.assertRaisesRegex(Stop,'F9',self.run_park)
        n=self.c.walk.call_count
        self.locate()
        self.assertEqual(mr.preview(self.at,NAME,2,travel=True)['street']['phase'],'arrival')
        with patch.object(mt,'run',side_effect=self.pickup):self.run_park(U)
        self.assertEqual(n,self.c.walk.call_count)

    def test_partial_surfaces_and_direction(self):
        line=[[i,0,100,0] for i in range(6)]
        known={(*a[:3],*b[:3]):np.eye(6)[i] for i,(a,b) in enumerate(zip(line,line[1:]))}
        with patch.object(ce,'surfaces',return_value=known):
            totals,slow=ce.classify(line,apply=True)
            self.assertEqual(slow,3)
            self.assertEqual([a[3] for a in line],[0,0,0,3,3,3])
            self.assertEqual(totals['height_mismatch'],1)
            self.assertEqual(ce.classify(line[::-1])[0]['unsampled'],5)
            known[tuple(line[0][:3]+line[1][:3])]=np.eye(6)[5]
            self.assertRaises(Stop,ce.classify,line)

    def test_unknown_terrain_keeps_short_pulses(self):
        with patch.object(ce,'surfaces',return_value={}):
            self.assertRaisesRegex(Stop,'F9',self.interrupt_late)
        self.assertEqual(self.c.walk.call_count,10)
        self.assertTrue(all(k.args[1]<=.18 for k in self.c.walk.call_args_list))

    def interrupt_late(self):
        self.pause=10
        self.run_park()

    def test_floor_ambiguity(self):
        self.graph.p[1]=self.graph.p[0]+[0,0,300]
        self.assertRaisesRegex(Stop,'重叠楼层',self.run_park)
        self.c.walk.assert_not_called()

    def test_gate_height(self):
        self.graph.p[-1,2]+=150
        self.assertRaisesRegex(Stop,'层高',self.run_park)
        self.c.walk.assert_not_called()

    def test_held_object(self):
        self.visible.return_value=True
        self.assertRaises(Stop,self.run_park)
        self.c.walk.assert_not_called()

    def test_river_gate_blocked(self):
        self.street(ce.RIVER)
        with patch('city_routes.panels',return_value=[dict(x=3855,y=457,radius=4)]):
            self.assertRaisesRegex(Stop,'起点之间受阻',r.run,self.c,self.at,T,travel=True)
        self.c.walk.assert_not_called()

    def test_river_interrupt_resume_one_engagement(self):
        self.street(ce.RIVER)
        self.pause=2
        self.assertRaisesRegex(Stop,'F9',r.run,self.c,self.at,T,travel=True)
        self.assertRaises(Stop,r.run,self.c,self.at,U)
        self.locate()
        self.assertEqual(r.street_preview(self.at,r.saved())['phase'],'resume')
        self.fight=False
        def follow(c,q,f,d,line,**kw):
            self.assertNotIn('street_leg',d)
            self.f=replace(f,x=q.x,y=q.y)
            if d['index']==r.SPOTS[0] and d['phase']=='go':
                self.fight=True
                raise r.ch.Encounter()
            return self.f
        def combat(c,j):
            self.assertTrue(r.saved()['engaged'])
            self.fight=False
            r.hunt.finish(j,{r.hunt.CLAWS[1]:1})
        def pin(c,at,ticket):
            st.write_json(self.world/'图钉恢复.json',dict(ticket=ticket,stage='可用',at=list(r.pin.END),recovered=[]))
        with patch('chest_run.follow',side_effect=follow),patch('wolf_hunt.combat',side_effect=combat) as fight, \
             patch('river_hunt.exploring',side_effect=lambda a:not self.fight),patch('recover_pin.run',side_effect=pin), \
             patch('chest_run.hud',return_value=True):
            r.run(self.c,self.at,U,travel=True)
            r.run(self.c,self.at,U,travel=True)
        self.assertEqual(fight.call_count,1)
        self.assertEqual(r.status(U),'结束')
        self.assertEqual(r.saved()['street_result']['steps'],self.c.walk.call_count)

    def test_river_drift(self):
        self.street(ce.RIVER)
        self.pause=2
        self.assertRaises(Stop,r.run,self.c,self.at,T,travel=True)
        self.f=replace(self.f,x=3855.,y=454.)
        self.assertRaisesRegex(Stop,'位置异常',r.run,self.c,self.at,U,travel=True)
        self.assertEqual(self.c.walk.call_count,2)

    def test_worker_options(self):
        for op in ('river','gatherroute'):
            raw=[NAME,3,True] if op=='gatherroute' else []
            args=raw+[dict(travel=True)]
            self.assertEqual(atlas_job.movement_options(op,args),(False,True,False))
            self.assertEqual(args,raw)
            for bad in ({},{'travel':1},{'travel':False},{'lifts':True},{'travel':True,'other':True}):
                self.assertRaises(Stop,atlas_job.movement_options,op,raw+[bad])
        self.assertRaises(Stop,atlas_job.movement_options,'chests',[dict(travel=True)])

    def test_api_options_and_control(self):
        for name,params in [('GatherRoute',dict(material=NAME,count=2,defend=True)),('RiverHunt',{})]:
            if name=='RiverHunt':self.street(ce.RIVER)
            def req(control=False,**kw):
                return api.process(self.at,name,dict(params,**kw),threading.Event(),control,None)
            self.assertNotIn('street',req())
            self.assertEqual(req(travel=True)['street']['inputs'],0)
            self.assertRaises(ValueError,req,travel=1)
            self.assertRaises(PermissionError,req,travel=True,commit=True)
            with patch('silver_api.launch',side_effect=Stop('dispatch')) as launch:
                self.assertRaisesRegex(Stop,'dispatch',req,True,travel=True,commit=True)
                self.assertEqual(launch.call_args.args[-1],([NAME,2,True] if params else [])+[dict(travel=True)])
        self.c.walk.assert_not_called()
