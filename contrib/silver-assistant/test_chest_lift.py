"""Offline street approach, ascent and reward checks with a simulated client."""
import contextlib
import threading
from unittest.mock import patch,call
from dataclasses import replace
import math
import test_chest_hook as hook
from test_map_fixture import MapCase
from client import Stop
import chest_lift as lift
import chest_run as ch
import atlas_store as st
import collection as co
import hook_step as hs
import silver_api as api


class Ascent(MapCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(st,'REV','synthetic-lift'))
        self.m=replace(self.at.db['BX0101'],unlock_marker=False)
        self.at.db[self.m.id]=self.m
        self.start=hs.Fix(251,205,90,1.36,30,.25)
        self.f=replace(self.start,x=286)
        self.c=hook.Mock(pid=123,hwnd=456)
        self.id=0
        self.c.grab.side_effect=self.frame
        hook.LandingChecks.simulate(self)
        self.c.scene_interval.side_effect=contextlib.nullcontext
        self.row=dict(lift=dict(kind='ascent',source=[264,205,-900],target=[286,205,100],trigger=5.12),
                      upper=hook.tile(),lower=dict(origin=[264,205],pitch=.5,npc=[[-26,0,'lane']],
                      cells=[[x,y,-90000,int(-8<=x<=-2)] for x in range(-40,12) for y in range(-14,15)]))
        def stub(name,**kw):return self.enterContext(patch(name,**kw))
        self.table=stub('chest_lift.table',return_value={'BX0101/123':self.row})
        self.index=stub('special_approach.index',return_value=[('123',self.row['lift'])])
        self.lane=stub('npc_lanes.index',return_value=(None,['lane']))
        stub('field_camera.observer',return_value=lambda a:True)
        stub('field_camera.locate',side_effect=lambda *a:self.pose)
        stub('grid_lift.reference',return_value=1)
        self.label=stub('grid_lift.label',side_effect=lambda *a:None if self.keys else (930,151))
        stub('grid_lift.lift_key',side_effect=lambda *a:None if self.keys else (930,151))
        for name in ('clear','same_spot','exploring'):stub('chest_lift.'+name,return_value=True)
        stub('chest_lift.describe',side_effect=lambda a:bool(a[100,30,0]))
        stub('chest_lift.same_view',side_effect=lambda a,b:a==b)
        stub('chest_run.icon_rows',return_value={})
        self.speed=3.85
        def move(key,seconds,*a):
            self.assertFalse(self.keys)
            theta=math.radians(self.pose.angle+45*hs.KEYS.index(key))
            n=self.speed*seconds+.09
            self.pose=replace(self.pose,x=self.pose.x+n*math.cos(theta),y=self.pose.y+n*math.sin(theta))
        self.c._move.side_effect=move

    def frame(self):
        a=hook.LandingChecks.frame(self)
        a[100,30]=int(bool(self.keys))
        return a

    def collect(self,ticket='first'):
        return co.run(self.c,self.at,1,False,ticket,lifts=True)

    def test_step_ascent_receipt(self):
        self.assertIn('1/1',self.collect())
        self.assertEqual(self.keys,['F','F'])
        self.assertEqual(co.load('宝箱巡查')['hook_history'][0]['kind'],'ascent')
        self.assertEqual(st.progress()[self.m.id],'已确认')
        self.assertEqual(self.c.button.call_args_list,[call('R',True),call('R',False)])

    def test_release_on_cancel(self):
        self.c._move.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.collect)
        self.c.button.assert_called_with('R',False)
        self.c.tap.assert_not_called()

    def test_no_prompt_no_key(self):
        self.label.side_effect=None
        self.label.return_value=None
        self.assertRaisesRegex(Stop,'升跃装置提示',self.collect)
        self.c.tap.assert_not_called()

    def test_failed_landing_never_reissued(self):
        self.f=self.start
        self.assertRaisesRegex(Stop,'落点',self.collect)
        self.assertEqual(co.load('宝箱巡查')['hook_leg']['stage'],'issued')
        self.assertRaises(Stop,self.collect,'retry')
        self.assertEqual(self.keys,['F'])
        self.assertFalse(st.progress())

    def test_resume_after_landing(self):
        walk=self.c.walk.side_effect
        self.c.walk.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.collect)
        self.assertFalse(co.snapshot(self.at,1)['can_start'])
        self.c.walk.side_effect=walk
        self.assertIn('1/1',self.collect('again'))
        self.assertEqual(self.keys,['F','F'])

    def test_missing_lane_and_competing_pad(self):
        self.lane.return_value=None
        self.assertIsNone(lift.entry(self.m))
        self.lane.return_value=(None,['lane'])
        self.index.return_value.append(('789',self.row['lift']))
        self.assertRaisesRegex(Stop,'多个升跃',self.collect)
        self.c.tap.assert_not_called()

    def test_preview_only(self):
        with patch.object(api,'launch') as launch:
            for task in ('CollectAll','ChestRun'):
                def view(p):return api.process(self.at,task,p,threading.Event(),False,None)
                self.assertNotIn('lift_candidates',view({}))
                self.assertRaises(ValueError,view,dict(lifts=1))
                self.assertRaises(PermissionError,view,dict(lifts=True,commit=True))
                data=view(dict(lifts=True))['lift_candidates']
                self.assertTrue(data['routes'][self.m.id]['has_street'])
                self.assertFalse(data['verified'] or data['inputs'])
            launch.assert_not_called()

    def test_lane_join_rejects_wall_other_floors_and_bad_heights(self):
        import numpy as np
        surface=lift.entrance(self.row)
        lower=self.row['lower']
        pos=replace(self.start,x=205)
        pts=np.array([[x,205,-900.] for x in range(205,254,2)])
        self.lane.return_value=pts,['lane'],[0,len(pts)],[False]
        via=lift.street_line(pos,surface,lower,[])
        self.assertTrue(via and surface.safe(via[-1].x,via[-1].y))
        self.assertTrue(all(a.distance(b)<=19 for a,b in zip([pos]+via,via)))
        wall=[dict(x=225,y=205,radius=3)]
        self.assertFalse(lift.street_line(pos,surface,lower,wall))
        pts[6,2]+=55
        self.assertFalse(lift.street_line(pos,surface,lower,[]))
        pts[6,2]-=55
        self.lane.return_value=np.vstack((pts,pts+[0,0,250])),['lane','roof'],[0,25,50],[False,False]
        self.assertFalse(lift.street_line(pos,surface,lower,[]))

    def test_narrow_landing_resumes_one_key_at_a_time(self):
        self.row['upper']['cells']=[p for p in self.row['upper']['cells'] if abs(p[1])<=6]
        blocked=True
        def step(key,sec,*a):
            self.assertIn(key,('W','A','S','D'))
            if self.keys and blocked:raise Stop('F9')
            r=math.radians(self.pose.angle+45*hs.KEYS.index(key))
            n=self.speed*sec+.09
            self.pose=replace(self.pose,x=self.pose.x+n*math.cos(r),y=self.pose.y+n*math.sin(r))
        self.c._move.side_effect=step
        self.assertRaisesRegex(Stop,'F9',self.collect)
        self.c.button.assert_called_with('R',False)
        self.assertEqual(self.keys,['F'])
        self.assertTrue(co.load('宝箱巡查')['hook_leg']['slow'])
        blocked=False
        self.assertIn('1/1',self.collect('again'))
        self.assertEqual(self.keys,['F','F'])
        self.c.walk.assert_not_called()

    def test_missed_move_and_excess_drift_stop(self):
        self.c._move.side_effect=lambda *a:None
        self.assertRaisesRegex(Stop,'停滞',self.collect)
        self.assertEqual(self.c._move.call_count,4)
        self.c.tap.assert_not_called()
        self.c.button.assert_called_with('R',False)
        def cross(*a):self.pose=replace(self.pose,y=self.pose.y+4)
        self.c._move.side_effect=cross
        self.assertRaises(Stop,self.collect,'again')
        self.c.tap.assert_not_called()

    def test_steps_survive_repeated_interruptions(self):
        self.c._move.side_effect=Stop('F9')
        self.assertRaisesRegex(Stop,'F9',self.collect)
        self.assertRaisesRegex(Stop,'F9',self.collect,'again')
        self.assertEqual(co.load('宝箱巡查')['lift_steps'],2)
        self.c.tap.assert_not_called()

    def test_do_not_jump_over_blocked_lane(self):
        f=self.pose=replace(self.start,x=215)
        self.c.walk.side_effect=lambda *a:None
        with patch.object(ch,'step_over') as jump:
            self.assertRaises(ch.Collision,ch.follow,self.c,self.m,f,dict(steps=0),[self.start],
                              precise=True,street_surface=lift.entrance(self.row))
            jump.assert_not_called()
        self.c.tap.assert_not_called()

    def test_swept_area_catches_notch_between_probe_rays(self):
        s=lift.entrance(self.row)
        f=self.start
        x,y=s.cell(f.x,f.y)
        s.cost.pop((x+5,y+1))
        # The axial displacement and the two diagonal extremes remain clear.
        for side in (0,.65,-.65):
            self.assertTrue(s.segment(f,f.x+7.8,f.y+side))
        self.assertFalse(s.swept(f,1.,0.,1.,7.8,.65))
        self.assertTrue(s.swept(f,-1.,0.,1.,3.,.65))

    def test_alternate_course_keeps_budget_and_all_speeds(self):
        s=lift.entrance(self.row)
        blocks=[dict(x=250,y=230,radius=2)]
        before=set(s.cost)
        with patch.object(s,'trial',side_effect=[None,8,7,5]) as trial:
            self.assertTrue(s.select_course(self.start,blocks,8))
            self.assertEqual(trial.call_args_list,[call(self.start,blocks,v,8) for v in (3.,3.,3.85,4.8)])
            self.assertEqual(s.width_weight,3.)
        self.assertEqual(set(s.cost),before)
        with patch.object(s,'trial',side_effect=[None,7,None]):
            self.assertFalse(s.select_course(self.start,blocks,8))
