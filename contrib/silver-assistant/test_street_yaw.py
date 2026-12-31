from dataclasses import replace
from copy import deepcopy
from itertools import count
from unittest.mock import Mock,patch
import numpy as np
from atlas_cv import Fix
from client import Stop
from test_map_fixture import MapCase
import city_travel as ct
import city_pilot
import grid_lane as lane
import grid_scout as gs
import street_yaw as sy


class TestStreetYaw(MapCase):
    def setUp(self):
        super().setUp()
        self.start=Fix(*sy.CENTER[:2],-95.61,1.37,23,.18)
        self.f=self.start
        self.m=self.at.db['GT0002']
        self.d=dict(last=[self.f.x,self.f.y],phase='walk',seconds=0,steps=0,
                    yaw=sy.begin(self.f,sy.CENTER[2]))
        self.c=Mock()
        self.cut=False
        self.follow=True
        self.long=0
        self.saved=None
        self.c.walk.side_effect=self.walk
        ticks=count()
        self.c.grab.side_effect=lambda:np.full((30,30,3),next(ticks)%255,np.uint8)
        self.fix=self.enterContext(patch('grid_grip.fix',side_effect=lambda a:self.f))
        self.enterContext(patch('city_travel.fix',side_effect=lambda *_:self.f))
        self.enterContext(patch('field_runner.ready',return_value=False))
        self.held=self.enterContext(patch('prism_task.visible',return_value=False))
        self.enterContext(patch('chest_routes.failed',return_value=[]))
        self.enterContext(patch('street_yaw.load'))
        self.enterContext(patch('atlas_store.BASE',self.world))
        (self.world/sy.FILE).touch()

    def save(self,m,d):
        self.saved=deepcopy(d)
        sy.validate(self.saved)

    def walk(self,key,sec):
        self.assertEqual(self.saved['yaw']['move'],[key,sec])
        delta=0
        if sec>.18:
            self.assertIn(key,('A','D'))
            self.long+=1
            if self.follow:delta=(1 if key=='D' else -1)*sec*12
        u,v=lane.direction(self.f.angle+delta/2+45*gs.KEYS.index(key))
        self.f=replace(self.f,x=self.f.x+u*sec*16,y=self.f.y+v*sec*16,angle=self.f.angle+delta)
        self.assertLessEqual(sy.near(self.f),sy.RADIUS)
        if self.cut and sec>.18:
            self.cut=False
            raise Stop('F9')

    def execute(self,walls=()):
        return sy.execute(self.c,self.m,self.d,self.f,list(walls),{},lambda:None,self.save)

    def test_resume(self):
        self.cut=True
        with self.assertRaisesRegex(Stop,'F9'):self.execute()
        self.d=deepcopy(self.saved)
        self.assertGreater(self.f.distance(self.start),3)
        self.execute()
        self.assertLessEqual(self.f.distance(self.start),.85)
        self.assertLessEqual(abs(sy.error(self.f.angle)),7.)
        self.assertEqual(self.saved['yaw']['phase'],'ready')
        self.assertEqual(self.long,self.saved['yaw']['pulses'])
        self.assertEqual(self.c.walk.call_count,self.saved['steps'])
        self.c.tap.assert_not_called()
        self.c.button.assert_not_called()

    def test_wrong_level_or_outside(self):
        self.assertIsNone(sy.begin(self.start,sy.CENTER[2]+25))
        self.assertIsNone(sy.begin(replace(self.start,y=self.f.y+5),sy.CENTER[2]))

    def test_already_aimed(self):
        self.f=replace(self.f,angle=-138)
        self.d['yaw']=sy.begin(self.f,sy.CENTER[2])
        self.execute()
        self.c.walk.assert_not_called()

    def test_no_response_and_restart(self):
        self.follow=False
        with self.assertRaisesRegex(Stop,'镜头没有跟随'):self.execute()
        self.assertEqual(self.long,2)
        self.assertLessEqual(self.f.distance(self.start),.85)
        self.assertEqual(self.saved['yaw']['phase'],'failed')
        n=self.c.walk.call_count
        self.d=deepcopy(self.saved)
        with self.assertRaisesRegex(Stop,'未重放'):self.execute()
        self.f=replace(self.f,angle=sy.TARGET)
        self.execute()
        self.assertEqual(n,self.c.walk.call_count)
        self.assertEqual(self.saved['yaw']['phase'],'ready')

    def test_obstacle(self):
        with self.assertRaisesRegex(Stop,'障碍'):self.execute([dict(x=self.f.x+12,y=self.f.y)])
        self.c.walk.assert_not_called()

    def test_missing_map(self):
        (self.world/sy.FILE).unlink()
        with self.assertRaises(Stop):self.execute()
        self.c.walk.assert_not_called()

    def test_stale(self):
        self.c.grab.side_effect=lambda:np.zeros((30,30,3),np.uint8)
        with self.assertRaises(Stop):self.execute()
        self.c.walk.assert_not_called()

    def test_holding_after_save(self):
        self.held.side_effect=[False,False,True]
        with self.assertRaises(Stop):self.execute()
        self.c.walk.assert_not_called()

    def test_drift_before_input(self):
        self.fix.side_effect=[self.f,self.f,replace(self.f,angle=-103)]
        with self.assertRaises(Stop):self.execute()
        self.c.walk.assert_not_called()

    def test_warp_after_interrupt(self):
        self.cut=True
        with self.assertRaises(Stop):self.execute()
        self.f=replace(self.f,x=self.f.x-12)
        n=self.c.walk.call_count
        with self.assertRaises(Stop):self.execute()
        self.assertEqual(self.c.walk.call_count,n)

    def test_no_translation(self):
        self.c.walk.side_effect=None
        with self.assertRaisesRegex(Stop,'受阻'):self.execute()
        self.assertEqual(self.c.walk.call_count,2)

    def test_foreign_and_corrupt_commands(self):
        for cmd in [['F',.1],['D',2.],['D',True],['WA',.76]]:
            self.d['yaw']['move']=cmd
            with self.assertRaises(Stop):sy.validate(self.d)
        self.d['yaw'].pop('move')
        self.d['yaw']['digest']='other'
        with self.assertRaises(Stop):sy.validate(self.d)

    def test_approach_speed(self):
        x,y,z=sy.CENTER
        tr=city_pilot.Track([[x,y,z,0],[x+80,y,z,0]])
        self.assertTrue(sy.on_route(tr))
        tr.max_pulse=.18
        action=tr.step(self.f,[],None,16)
        self.assertLessEqual(action[1],.18)
        tr.cursor=20.
        self.assertFalse(sy.on_route(tr))
