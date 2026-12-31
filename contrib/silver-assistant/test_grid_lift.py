"""Synthetic receipts, camera guards and frame checks. No desktop input."""
from dataclasses import replace
from threading import Event
from unittest.mock import MagicMock,patch
import numpy as np
import atlas_job
import atlas_store as st
import silver_api as api
import grid_lift as gl
from test_map_fixture import MapCase
from client import Stop
from resumable import TaskReader
from vision import Word

class LiftTests(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['GT0002'],id=gl.TARGET,floor='surface',x=4968,y=612.8)
        self.at.db[gl.TARGET]=self.m
        self.f=gl.ch.Fix(4993.8,615.2,-50,1.37,22,.3)
        self.g=replace(self.f,x=5004.35,y=614.36)
        self.a=np.zeros((1080,1920,3),np.uint8)
        self.b=self.a.copy()
        self.b[300,600]=128
        self.c=MagicMock()
        self.c.grab.side_effect=[self.a,self.b]
        self.id='a'*32

    def test_previews_without_input(self):
        with patch.object(api,'launch') as start:
            def submit(**p):return api.process(self.at,'GridLift',p,Event(),False,None)
            data=submit(id=gl.TARGET)
            self.assertFalse(data['solved'] or data['collected'] or data['key_configured'])
            self.assertTrue(data['preview'])
            with self.assertRaises(PermissionError):submit(id=gl.TARGET,commit=True)
            for p in [{},{'id':'GT0002'},{'id':gl.TARGET,'via':[]},{'id':gl.TARGET,'commit':1}]:
                with self.assertRaises(ValueError):submit(**p)
            start.assert_not_called()
        with self.assertRaises(Stop):gl.reference()
        for m in (None,replace(self.m,x=4000),replace(self.m,item='chest_white')):
            with self.assertRaises(ValueError):gl.validate(m)

    def test_key_must_be_unique(self):
        t=np.random.default_rng(1).integers(0,256,(23,24,3),dtype=np.uint8)
        self.a[470:493,604:628]=t
        self.assertEqual(gl.lift_key(self.a,t),(616,481))
        self.a[520:543,604:628]=t
        self.assertIsNone(gl.lift_key(self.a,t))

    def test_half_pixel_key_and_mixed_duplicates(self):
        t=np.random.default_rng(2).integers(0,256,(23,24,3),dtype=np.uint8)
        phase=gl.cv2.warpAffine(t,np.float32([[1,0,.5],[0,1,.5]]),(24,23),
                                flags=gl.cv2.INTER_CUBIC,borderMode=gl.cv2.BORDER_REPLICATE)
        self.a[470:493,604:628]=phase
        self.assertEqual(gl.lift_key(self.a,t),(616,481))
        self.a[520:543,604:628]=t
        self.assertIsNone(gl.lift_key(self.a,t))

    def test_landing_requires_stable_exit(self):
        with patch.object(gl,'exploring',return_value=True),patch.object(gl.ch,'words',return_value=[
                Word('离开突发事件区域',959,912,.87)]) as notice:
            self.assertTrue(gl.landed(self.f,[self.a,self.b],[self.g]*2))
            for bad in [self.f,replace(self.g,error=.93),replace(self.g,count=7),replace(self.g,x=5006.2)]:
                self.assertFalse(gl.landed(self.f,[self.a,self.b],[self.g,bad]))
            self.assertFalse(gl.landed(self.f,[self.a]*2,[self.g]*2))
            notice.return_value=[Word('完成突发事件',959,912,.95)]
            self.assertFalse(gl.landed(self.f,[self.a,self.b],[self.g]*2))

    def test_confirm_stops_on_change_before_f(self):
        hit=((616,481),11)
        for hit2 in (None,((616,481),12),((640,481),11),hit):
            self.c.grab.side_effect=[self.a,self.b,self.b]
            with patch.object(gl,'read',side_effect=[hit,hit2]),patch.object(gl,'words',return_value=[]), \
                    patch.object(gl,'exploring',return_value=True),patch.object(gl,'lift_key',return_value=hit[0]), \
                    patch.object(gl,'same_spot',return_value=True),patch('ash_flow.locator') as loc:
                loc.return_value.solve.return_value=self.g
                with self.assertRaises(Stop):gl.confirm(self.c,self.f,None)
            self.c.tap.assert_not_called()

    def simulated(self):
        for name,value in [('grid_lift.reference',None),('grid_lift.confirm',((616,481),11)),
                           ('field_runner.ready',False),('grid_lift.exploring',True),
                           ('chest_run.grid_departure',True)]:
            self.enterContext(patch(name,return_value=value))
        self.enterContext(patch('chest_run.position',side_effect=[self.f,self.g]))
        self.enterContext(patch('ash_flow.locator')).return_value.solve.return_value=self.g

    def test_stop_does_not_repeat_input(self):
        self.simulated()
        self.c.tap.side_effect=Stop('F9')
        with self.assertRaises(Stop):gl.run(self.c,self.at,self.id)
        self.assertEqual(atlas_job.outcome('gridlift',gl.TARGET,self.id,Stop('F9')),'待核验')
        for ticket in (self.id,'b'*32):
            with self.assertRaises(Stop):gl.run(self.c,self.at,ticket)
        self.c.tap.assert_called_once_with('F',.105)
        self.assertFalse(st.progress())

    def test_complete_only_for_this_ticket(self):
        self.simulated()
        gl.run(self.c,self.at,self.id)
        gl.run(self.c,self.at,self.id)
        self.c.tap.assert_called_once()
        self.assertEqual(atlas_job.outcome('gridlift',gl.TARGET,self.id),'结束')
        self.assertEqual(atlas_job.outcome('gridlift',gl.TARGET,'b'*32),'目标未达')
        self.assertFalse(gl.record()['solved'] or gl.record()['collected'] or st.progress())

    def test_scene_notifications_unwind(self):
        c=MagicMock(aligning=False,placement=False,on_commit=False)
        with self.assertRaises(Stop):
            with TaskReader.scene_interval(c):
                self.assertTrue(c.aligning)
                raise Stop('F9')
        self.assertFalse(c.aligning)
        c._anchor.assert_called_once()
        c.world.assert_called_once()
        for layer in (c._tab_app,c.interval):
            layer.return_value.__exit__.assert_called_once()
        c.placement=True
        with self.assertRaises(Stop):
            with TaskReader.scene_interval(c):self.fail('unexpected entry')
