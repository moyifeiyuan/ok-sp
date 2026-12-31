from dataclasses import replace
from itertools import count
from unittest.mock import Mock,patch
import numpy as np
import atlas_store as st
from atlas_cv import Fix
from client import Stop
import field_runner
import grid_lane as lane
import grid_scout as gs
import grid_vantage as gv
from test_map_fixture import MapCase


class ViewTest(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['GT0002'],id='SP1234',floor='surface',x=120.,y=100.)
        self.at.db[self.m.id]=self.m
        self.box=self.at.db['BX0104']
        self.d=dict(id=self.m.id,instance=10,points=dict(core=[100.,100.,1000.],chest_frame=[120.,100.,940.]))
        h=np.full((115,115),10250,np.int16)
        goals=np.zeros_like(h,bool)
        goals[42,57]=True
        self.a=gv.Surface(h,goals,[100.,100.,1000.,10,.512])
        self.f=Fix(82.08,100.,90.,1.37,23,.23)
        def mock(key,**opts):return self.enterContext(patch(key,**opts))
        mock('grid_chain.binding',return_value=(self.box,self.d,1))
        mock('grid_scout.layout',return_value=self.d)
        mock('grid_vantage.area',return_value=self.a)
        self.fix=mock('grid_grip.fix',side_effect=lambda im:self.f)
        self.meter=mock('grid_core.meters',side_effect=lambda *a:round(self.f.distance(self.m)/2.56))
        self.detect=mock('grid_core.detect',return_value=(960,530))
        mock('field_runner.ready',return_value=False)
        self.held=mock('prism_task.visible',return_value=False)
        mock('prism_task.profile',return_value={})
        mock('chest_routes.failed',return_value=[])
        field_runner.profile().touch()
        self.c=Mock()
        ticks=count()
        self.c.grab.side_effect=lambda:np.full((30,30,3),next(ticks)%255,np.uint8)
        self.c.walk.side_effect=self.move

    def move(self,key,sec):
        u,v=lane.direction(self.f.angle+45*gs.KEYS.index(key))
        self.f=replace(self.f,x=self.f.x+u*16*sec,y=self.f.y+v*16*sec)

    def go(self,ticket='one',**opts):
        return gs.run(self.c,self.at,self.m,ticket,**opts)

    def test_resume(self):
        def interrupt(key,sec):
            self.move(key,sec)
            raise Stop('F9')
        self.c.walk.side_effect=interrupt
        before=st.progress()
        with self.assertRaisesRegex(Stop,'F9'):self.go()
        self.c.walk.side_effect=self.move
        self.go('two')
        row=gs.result(self.m.id,'two')
        self.assertTrue(row['resumed'])
        self.assertTrue(gs.complete(row,self.m.id,'two'))
        self.assertFalse(gs.complete(dict(row,steps=99),self.m.id,'two'))
        self.assertFalse(gs.complete(row,self.m.id,'one'))
        self.assertEqual(st.progress(),before)
        self.assertFalse(row['solved'] or row['collected'])
        self.c.tap.assert_not_called()

    def test_gap_step_and_wall(self):
        for z in (-1,22400):
            self.a.h[32,:]=z
            with self.assertRaises(Stop):self.go()
        self.a.h[32,:]=20500
        with self.assertRaises(Stop):self.a.route(self.f,[dict(x=82,y=100)])
        self.c.walk.assert_not_called()

    def test_wrong_heading(self):
        self.f=replace(self.f,angle=-90.)
        with self.assertRaises(Stop):self.go()
        self.c.walk.assert_not_called()

    def test_bad_distance(self):
        self.meter.side_effect=lambda *a:38
        with self.assertRaises(Stop):self.go()
        self.c.walk.assert_not_called()

    def test_stale(self):
        self.c.grab.side_effect=lambda:np.zeros((30,30,3),np.uint8)
        with self.assertRaises(Stop):self.go()
        self.c.walk.assert_not_called()

    def test_before_movement(self):
        self.fix.side_effect=[self.f,self.f,replace(self.f,angle=95.)]
        with self.assertRaises(Stop):self.go()
        self.c.walk.assert_not_called()

    def test_held(self):
        self.held.return_value=True
        with self.assertRaises(Stop):self.go()
        self.c.walk.assert_not_called()

    def test_no_grip(self):
        for options in [dict(grip=True),dict(carry=True)]:
            with self.assertRaises(Stop):self.go(**options)
        self.c.begin.assert_not_called()

    def test_stuck(self):
        self.c.walk.side_effect=None
        with self.assertRaisesRegex(Stop,'受阻'):self.go()
        self.assertEqual(self.c.walk.call_count,2)

    def test_uncertain(self):
        self.f=replace(self.f,x=92.32)
        self.detect.side_effect=[(960,530),None]
        self.go()
        self.assertEqual(gs.result(self.m.id,'one')['phase'],'待核实视角')
        self.c.walk.assert_not_called()

    def test_relocate(self):
        self.f=replace(self.f,x=92.32)
        self.a.goals[42,61]=True
        self.detect.side_effect=[None,None,(960,530),(970,530)]
        self.go()
        self.assertTrue(gs.complete(gs.result(self.m.id,'one'),self.m.id,'one'))
        self.assertGreater(self.c.walk.call_count,0)

    def test_corrupt_resume(self):
        self.c.walk.side_effect=Stop('F9')
        with self.assertRaises(Stop):self.go()
        r=gs.result(self.m.id,'one')
        st.write_json(self.world/'观察核心-SP1234.json',dict(r,seconds=.12,steps=-1))
        with self.assertRaisesRegex(Stop,'断点'):self.go('two')
        self.assertEqual(self.c.walk.call_count,1)
