"""Synthetic navigation, no player data, game or input."""
from dataclasses import replace
import json,threading
from unittest.mock import patch
from unittest import TestCase
import numpy as np
import atlas_store as st
import city_routes as city
import city_travel as travel
import grid_lane as lane
import grid_prize as prize
import silver_api as api
import test_grid_catch as fx
from client import Stop


class Streets(TestCase):
    def test_ground_coverage_is_directional_and_no_guessing(self):
        line=[[0.,0.,1.,0],[3.,4.,1.,0],[6.,8.,1.,1]]
        known={(0.,0.,1.,3.,4.,1.):np.array([2.,1.,1.,0.,1.])}
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as tmp,patch.object(st,'BASE',Path(tmp)):
            self.assertEqual(city.coverage(line)['unsampled'],10)
            (Path(tmp)/city.GROUND).write_bytes(b'bad')
            self.assertEqual(city.coverage(line)['unsampled'],10)
            with patch('city_routes._surface_index',return_value=known):
                result=city.coverage(line)
                self.assertEqual((result['supported'],result['unsampled']),(2.,5.))
                self.assertEqual(city.coverage(line[::-1])['unsampled'],10)

    def test_gate_outward_only(self):
        walls=[dict(x=5,y=5,radius=3)]
        self.assertTrue(city.blocked((4,5),(7,5),walls))
        self.assertTrue(city.blocked((1,5),(9,5),walls))
        self.assertFalse(city.blocked((4,5),(1,5),walls))

    def test_layer_ambiguity_and_avoidance(self):
        street=city.Streets(np.array([[0,0,0],[0,0,300],[10,0,0],[20,0,0],[10,10,0]]),
                            np.array([[0,2,0],[2,3,0],[0,4,1],[4,3,0]]),np.arange(5))
        with patch('city_routes.panels',return_value=[]):
            with self.assertRaisesRegex(Stop,'重叠'):street.find((0,0),{3:0},[])
            line,_=street.find((0,0),{3:0},[dict(x=10,y=0,radius=4)],height=0)
            self.assertIn([10.,10.,0.,1],line)
            self.assertEqual(line[-1][:2],[20.,0.])

    def test_mid_connector_only_for_unique_same_level_stall(self):
        p=np.array([[x,0,300] for x in (-30,-10,0,10,30)]+[[0,0,900]])
        edges=np.array([[i,i+1,3] for i in range(4)])
        street=city.Streets(p,edges,np.array([1,-7,-7,-7,1,-9]))
        obstacle=[dict(x=12,y=0,radius=8)]
        with patch('city_routes.panels',return_value=[]):
            for h,barriers in ((None,obstacle),(300,[]),(400,obstacle),(300,[dict(x=6,y=0,radius=8)])):
                with self.assertRaises(Stop):street.find((0,0),{0:0},barriers,height=h)
            line,_=street.find((0,0),{0:0},obstacle,height=300)
            self.assertEqual((line[1][3],line[-1][0]),(3,-30))
            street.p[5,2]=300
            with self.assertRaises(Stop):street.find((0,0),{0:0},obstacle,height=300)

    def circuit(self,*,height=120,ranks=(3,3,3,3,3),extra=(),solid=frozenset()):
        points=np.array([[0,0,120],[20,0,120],[20,20,120],[0,20,120],[0,0,height]],float)
        edges=np.array([(i,i+1,0) for i in range(4)]+list(extra))
        return city.Streets(points,edges,np.array(ranks),solid=solid)

    def test_closed_patrol_detour_keeps_join_once_and_preserves_open_route(self):
        street=self.circuit()
        wall=dict(x=20,y=10,radius=8)
        with patch('city_routes.panels',return_value=[]):
            direct,_=street.find((20,0),{3:0},[],height=120)
            self.assertIn([20.,20.,120.,0],direct)
            with self.assertRaises(Stop):street.find((20,0),{3:0},[wall])
            path,goal=street.find((20,0),{3:0},[wall],height=120)
            self.assertEqual(goal,3)
            self.assertEqual([r[:2] for r in path[1:]],[[20,0],[0,0],[0,20]])
            self.assertFalse(any(city.blocked(x,y,[wall]) for x,y in zip(path,path[1:])))
            self.assertEqual(street.find((20,0),{3:0},[wall],height=120)[0],path)

    def test_closed_patrol_rejects_mismatches_and_blocked_edges(self):
        self.assertFalse(self.circuit(height=120.01).loop_ends())
        self.assertFalse(self.circuit(ranks=(3,3,3,3,4)).loop_ends())
        self.assertFalse(self.circuit(ranks=(-1,)*5).loop_ends())
        self.assertFalse(self.circuit(extra=[(0,2,0)]).loop_ends())
        street=self.circuit()
        with patch('city_routes.panels',return_value=[]),self.assertRaises(Stop):
            street.find((20,0),{3:0},[dict(x=20,y=10,radius=8),dict(x=10,y=0,radius=3)],height=120)

    def test_parallel_street_entry_checks_swept_body(self):
        from unittest.mock import Mock
        field=Mock()
        field.near.return_value=[10]
        field.clear.side_effect=lambda ids,start,end,z,t,linear:bool(end[0]==0)
        # The closest endpoint is across a wall. Only the other entry is valid.
        pts=np.array([[0,0,120],[5,0,120],[0,22,120],[30,30,120]])
        street=city.Streets(pts,np.array([[0,2,0],[1,2,0],[2,3,0]]),np.arange(4),solid=frozenset({2}))
        with patch('city_routes.panels',return_value=[]),patch('city_clearance.load',return_value=field):
            path,_=street.find((4,0),{2:0},[dict(x=60,y=20,radius=8)],height=120)
            self.assertEqual(path[1][:2],[0.,0.])
            self.assertTrue(field.clear.call_args.kwargs['linear'])
            field.clear.side_effect=None
            field.clear.return_value=False
            with self.assertRaisesRegex(Stop,'安全接入'):
                street.find((4,0),{2:0},[dict(x=60,y=20,radius=8)],height=120)

    def test_bounded_second_hook_detour_allowance(self):
        hook={'gateway':'hook10120'}
        self.assertEqual(travel.step_limit(hook),2700)
        leg=dict(detours=1,height=120,walls=[dict(x=20,y=0,radius=8)])
        for missing in ('height','walls','detours'):
            partial=leg.copy()
            del partial[missing]
            self.assertEqual(travel.step_limit(hook,partial),2700)
        self.assertEqual(travel.step_limit(hook,leg),3600)
        self.assertEqual(travel.step_limit(hook,dict(leg,detours=3)),3600)
        self.assertEqual(travel.step_limit({'gateway':'river'},leg),travel.MAX_STEPS)

    def test_missing_incoming_support(self):
        valid=np.ones((72,72),bool)
        area=city.gc.Chart(np.zeros((72,72),np.int16),valid,valid,~valid,[0,0],36,1,1.)
        valid[36,:]=False
        road=[[-70.,0.,32260,0],[-2.,0.,32260,0],[2.,0.,32260,0]]
        with self.assertRaisesRegex(Stop,'连续'):city.approach(road,area,valid,[5,0,32260])
        road.append([11.,0.,32260,0])
        path=city.approach(road,area,valid,[15,0,32260])
        self.assertEqual(path[-1][:2],[15.,0.])


class Travel(fx.CatchFixture):
    def setUp(self):
        super().setUp()
        self.f=replace(self.f,y=190.)
        self.enterContext(patch('city_routes.panels',return_value=[]))
        self.enterContext(patch('city_routes.local',return_value=None))
        self.traffic=self.enterContext(patch('city_traffic.sample',return_value=dict(state='quiet')))
        self.plan=self.enterContext(patch('city_routes.plan',side_effect=self.line_for))
        self.pause=-1
        self.c.walk.side_effect=self.move
        self.no_inputs=self.enterContext(patch('silver_api.launch',side_effect=AssertionError))

    def line_for(self,f,data,blocked,*,height=None):
        line=[[f.x,f.y,32260,0]]
        if blocked:line.extend([[f.x+22,f.y,32260,1],[f.x+22,120,32260,0]])
        return line+[[120.,100.,32260,3]]

    def move(self,key,sec):
        row=travel.read(self.m,self.info)
        self.assertEqual(row['seconds'],sec)
        self.assertEqual(row['last'],[self.f.x,self.f.y])
        dx,dy=lane.direction(self.f.angle+45*travel.scout.KEYS.index(key))
        self.f=replace(self.f,x=self.f.x+dx*sec*16,y=self.f.y+dy*sec*16)
        if self.c.walk.call_count==self.pause:raise Stop('F9')

    def go(self,ticket='one'):
        travel.run(self.c,self.at,self.m,self.info,ticket)

    def test_resume_inside_connector(self):
        self.pause=11
        with self.assertRaisesRegex(Stop,'F9'):self.go()
        old=self.f
        st.write_json(self.world/'上次定位.json',dict(x=old.x,y=old.y))
        p=travel.preview(self.m,self.info)
        self.assertTrue(p['remaining']<p['distance'] and p['phase']=='resume')
        self.go('two')
        self.assertLess(abs(self.f.y-100),1.2)
        row=travel.read(self.m,self.info)
        self.assertEqual((row['phase'],row['ticket']),('arrival','two'))
        self.assertEqual(self.plan.call_args.args[0].y,190)
        self.c.button.assert_not_called()
        self.c.tap.assert_not_called()
        self.assertFalse(st.progress())

    def test_motion_brake_and_resume(self):
        # A straight approach allows the original .94 s pulse. A tight road
        # would cap at .18 s even if braking were accidentally disabled.
        self.plan.side_effect=lambda f,data,blocked,**kw:[
            [f.x,f.y,32260,0],[f.x,128.,32260,0],[120.,100.,32260,3]]
        self.pause=2
        with patch('atlas_motion.feedback',side_effect=[dict(reversal=True,return_cm=95)]):
            with self.assertRaisesRegex(Stop,'F9'):self.go()
        row=travel.read(self.m,self.info)
        self.assertEqual(row['brake_steps'],3)
        self.assertGreater(self.c.walk.call_args_list[0].args[1],.18)
        self.assertLessEqual(self.c.walk.call_args.args[1],.18)
        for v in (True,4,-1):
            with self.assertRaises(Stop):travel.validate_record(dict(row,brake_steps=v,checksum=travel.digest(dict(row,brake_steps=v))),self.m,self.info)
        self.go('resume')
        self.assertTrue(all(r.args[1]<=.18 for r in self.c.walk.call_args_list[2:5]))
        self.assertGreater(self.c.walk.call_args_list[5].args[1],.18)
        self.assertEqual(travel.read(self.m,self.info)['brake_steps'],0)
        self.c.button.assert_not_called()
        self.c.tap.assert_not_called()

    def test_replan_after_three_stalls(self):
        def stall(key,sec):
            if self.c.walk.call_count>3:self.move(key,sec)
        self.c.walk.side_effect=stall
        self.go()
        row=travel.read(self.m,self.info)
        self.assertEqual((row['phase'],row['detours']),('arrival',1))
        self.assertEqual(len(row['walls']),1)

    def test_clearance_conflict_replans_before_moving(self):
        step=travel.pilot.Track.step
        first=[]
        def block(track,*args):
            if not first:
                first.append(True)
                raise travel.pilot.NoStride('solid')
            self.assertIn('height',self.plan.call_args.kwargs)
            self.assertTrue(self.plan.call_args.args[2])
            return step(track,*args)
        with patch.object(travel.pilot.Track,'step',block):
            self.go()
        result=travel.read(self.m,self.info)
        self.assertEqual((result['phase'],result['detours']),('arrival',1))
        self.assertEqual(len(result['walls']),1)
        self.c.tap.assert_not_called()

    def test_non_geometric_stop_does_not_change_route(self):
        with patch.object(travel.pilot.Track,'step',side_effect=Stop('F9')):
            with self.assertRaisesRegex(Stop,'F9'):self.go()
        self.assertEqual(self.plan.call_count,1)
        self.c.walk.assert_not_called()

    def stall_once(self,*observations):
        self.c.walk.side_effect=lambda k,s:self.move(k,s) if self.c.walk.call_count>1 else None
        self.traffic.side_effect=[dict(state=v) if isinstance(v,str) else v for v in observations]

    def test_wait_for_two_consecutive_quiet_windows(self):
        self.stall_once('moving','quiet','moving','quiet','quiet')
        self.go()
        d=travel.read(self.m,self.info)
        self.assertNotIn('traffic_wait',d)
        self.assertEqual((self.traffic.call_count,d['detours']),(5,0))
        self.assertLessEqual(self.c.walk.call_args_list[1].args[1],.18)
        self.c.tap.assert_not_called()

    def test_continuous_traffic_detours_locally(self):
        self.stall_once(*(['moving']*6))
        self.go()
        d=travel.read(self.m,self.info)
        self.assertEqual((d['phase'],d['detours'],len(d['walls'])),('arrival',1,1))
        self.assertFalse(travel.ch.paths.failed())

    def test_traffic_resume_requires_fresh_pair(self):
        self.stall_once('moving','quiet',Stop('F9'))
        with self.assertRaisesRegex(Stop,'F9'):self.go()
        d=travel.read(self.m,self.info)
        w=d['traffic_wait']
        self.assertEqual((d['steps'],d['seconds'],w['rounds'],w['seen']),(1,0,2,True))
        for change in (dict(rounds=6),dict(step=2),dict(seen=1),dict(at=[0,0])):
            bad=dict(d,traffic_wait=dict(w,**change))
            with self.assertRaises(Stop):
                travel.validate_record(dict(bad,checksum=travel.digest(bad)),self.m,self.info)
        def clear(reader):
            self.assertEqual(self.c.walk.call_count,1)
            return dict(state='quiet')
        self.traffic.side_effect=clear
        self.go('new')
        self.assertEqual(self.traffic.call_count,5)
        self.assertEqual(travel.read(self.m,self.info)['phase'],'arrival')

    def test_traffic_refuses_new_heading(self):
        self.stall_once('moving',Stop('F9'))
        with self.assertRaisesRegex(Stop,'F9'):self.go()
        self.f=replace(self.f,angle=self.f.angle+3)
        with self.assertRaisesRegex(Stop,'朝向'):self.go('new')
        self.assertEqual(self.c.walk.call_count,1)

    def test_unstable_traffic_never_releases(self):
        self.stall_once(*(['camera','frozen','uncertain']*2))
        with self.assertRaisesRegex(Stop,'稳定'):self.go()
        self.assertEqual(self.c.walk.call_count,1)
        self.assertEqual(travel.read(self.m,self.info)['traffic_wait']['rounds'],0)

    def test_grip_during_wait(self):
        self.stall_once()
        def grip(reader):
            self.held=True
            return dict(state='quiet')
        self.traffic.side_effect=grip
        with self.assertRaisesRegex(Stop,'持物'):self.go()
        self.assertEqual(self.c.walk.call_count,1)

    def test_extension_recovers_without_replacing_original_route(self):
        self.stall_once(*(['moving']*6+['quiet',Stop('F9')]))
        def far(f,data,blocked,*,height=None):
            if blocked:return [[120.,190.,32260,0],[370.,190.,32260,0],[120.,100.,32260,3]]
            return self.line_for(f,data,blocked,height=height)
        self.plan.side_effect=far
        with self.assertRaisesRegex(Stop,'F9'):self.go()
        d=travel.read(self.m,self.info)
        self.assertEqual(d['traffic_wait']['rounds'],7)
        self.assertTrue(d['traffic_wait']['extended'])
        self.assertEqual((d['walls'],d['detours'],self.c.walk.call_count),([],0,1))
        self.traffic.side_effect=[dict(state='quiet')]*2
        self.go('again')
        self.assertEqual(self.traffic.call_count,10)
        self.assertEqual(travel.read(self.m,self.info)['detours'],0)

    def test_failed_detour_keeps_fresh_observation_and_original_digest(self):
        def dead_end(f,data,blocked,*,height=None):
            if blocked:raise Stop('无可用替代路')
            return self.line_for(f,data,blocked,height=height)
        self.plan.side_effect=dead_end
        self.stall_once(*(['moving']*14))
        with self.assertRaisesRegex(Stop,'无可用'):self.go()
        d=travel.read(self.m,self.info)
        self.assertEqual((d['phase'],d['walls'],d['detours'],d['steps']),('walk',[],0,1))
        self.assertEqual((d['traffic_wait']['rounds'],d['traffic_wait']['seen']),(0,True))
        self.assertEqual(d['route'],travel.digest(self.line_for(self.f,self.info,[])))
        self.traffic.side_effect=[dict(state='quiet')]*2
        self.go('clear')
        self.assertEqual((self.traffic.call_count,travel.read(self.m,self.info)['phase']),(16,'arrival'))

    def test_quiet_at_sixth_window_requires_one_more(self):
        self.stall_once(*(['moving']*5+['quiet','quiet']))
        self.go()
        self.assertEqual(self.traffic.call_count,7)
        self.assertFalse(travel.read(self.m,self.info)['walls'])

    def test_failed_static_plan_does_not_consume_detour(self):
        self.c.walk.side_effect=None
        def dead_end(f,data,blocked,*,height=None):
            if blocked:raise Stop('无路')
            return self.line_for(f,data,blocked,height=height)
        self.plan.side_effect=dead_end
        with self.assertRaisesRegex(Stop,'无路'):self.go()
        d=travel.read(self.m,self.info)
        self.assertEqual((d['phase'],d['walls'],d['detours'],d['seconds']),('walk',[],0,0.))
        self.assertEqual(self.c.walk.call_count,3)
        self.c.walk.side_effect=self.move
        self.plan.side_effect=self.line_for
        self.go('again')
        self.assertEqual(travel.read(self.m,self.info)['detours'],1)

    def test_stall_limit(self):
        self.c.walk.side_effect=None
        with self.assertRaises(Stop):self.go()
        self.assertLessEqual(self.c.walk.call_count,12)
        self.c.tap.assert_not_called()

    def test_resume_rejects_teleport_and_edited_record(self):
        self.pause=2
        with self.assertRaisesRegex(Stop,'F9'):self.go()
        old=self.f
        self.f=replace(old,x=200)
        with self.assertRaisesRegex(Stop,'位置异常'):self.go()
        self.f=old
        p=travel.path(self.m.id)
        row=json.loads(p.read_text('utf8'))
        row['steps']=0
        st.write_json(p,row)
        with self.assertRaisesRegex(Stop,'变更'):self.go()
        self.assertEqual(self.c.walk.call_count,2)

    def test_resume_rejects_changed_path(self):
        self.pause=3
        with self.assertRaisesRegex(Stop,'F9'):self.go()
        self.plan.side_effect=lambda *a,**kw:[[120.,190.,32260,0],[120.,100.,32260,1]]
        with self.assertRaisesRegex(Stop,'重建'):self.go()
        self.assertEqual(self.c.walk.call_count,3)

    def test_local_fix_only_when_confirmed(self):
        weak=replace(self.f,count=12,error=.44)
        strong=replace(self.f,count=55,x=self.f.x+.3)
        with patch('chest_run.position',return_value=weak),patch('ash_flow.near_map') as local,patch('ash_flow.locator') as global_map:
            global_map.return_value.fix.return_value=weak
            local.return_value.fix.return_value=strong
            self.assertEqual(travel.fix(self.c,None),strong)
            for invalid in (weak,replace(strong,angle=weak.angle+2),replace(strong,x=weak.x+2),
                            replace(strong,scale=weak.scale+.03),replace(strong,error=.91)):
                local.return_value.fix.return_value=invalid
                with self.assertRaises(Stop):travel.fix(self.c,None)
        self.c.walk.assert_not_called()

    def test_bad_pose_or_holding(self):
        self.f=replace(self.f,count=4)
        with self.assertRaisesRegex(Stop,'定位'):self.go()
        self.held=True
        with self.assertRaisesRegex(Stop,'持物'):self.go()
        self.c.walk.assert_not_called()

    def test_already_on_corridor(self):
        self.f=replace(self.f,y=93.)
        self.go()
        self.c.walk.assert_not_called()
        self.plan.assert_not_called()

    def test_option_boolean_preview_only(self):
        st.write_json(self.world/'上次定位.json',dict(x=120.,y=190.))
        k=dict(id=self.m.id,travel=True)
        with patch('grid_prize.validate',return_value=((self.box,self.info,123),{})),patch('grid_platform.preview',return_value={}):
            for val in (1,'true',None):
                with self.assertRaises(ValueError):api.prepare(self.at,'GridRun',dict(k,travel=val))
            result=api.process(self.at,'GridRun',k,threading.Event(),False,None)
            self.assertFalse(result['street']['verified'] or result['street']['inputs'])
            self.assertFalse(travel.path(self.m.id).exists())
            self.assertNotIn('street',prize.preview(self.at,self.m))
            with self.assertRaises(PermissionError):api.process(self.at,'GridRun',dict(k,commit=True),threading.Event(),False,None)
            with patch('grid_catch.saved',return_value={'phase':'held'}):
                self.assertEqual(prize.preview(self.at,self.m,travel=True)['street']['phase'],'skip')
                with patch('city_travel.run',side_effect=AssertionError),patch('grid_scout.run',side_effect=Stop('resume')):
                    with self.assertRaisesRegex(Stop,'resume'):prize.run(self.c,self.at,self.m,'two',travel=True)
