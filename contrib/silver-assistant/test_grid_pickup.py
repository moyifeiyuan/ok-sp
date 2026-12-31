from dataclasses import replace
from itertools import count
from contextlib import nullcontext
import math
from unittest.mock import Mock,call,patch
import threading
import numpy as np
import grid_pickup as gp
import grid_scout as gs
import grid_vantage as gv
import grid_hook as gh
import atlas_store as st
import silver_api as api
from atlas_job import outcome
from atlas_cv import Fix
from client import Stop
from test_map_fixture import MapCase


class UpperTest(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['GT0002'],id=gh.TARGET,floor='surface',x=107.,y=90.)
        self.at.db[self.m.id]=self.m
        self.box=self.at.db['BX0104']
        self.data=dict(id=self.m.id,instance=11261002,
                       points=dict(core=[100.,100.,1000.],chest_frame=[107.,90.,40.],pedestal=[107.,90.,40.]))
        self.f=Fix(90.41,97.79,90.,1.37,23,.23)
        self.held=False
        self.a=gv.Surface(np.full((115,115),10750,np.int16),np.ones((115,115),bool),[100.,100.,1000.,11261002,.512])
        self.a.views=self.a.goals.copy()
        self.c=Mock()
        self.c.scene_interval.side_effect=nullcontext
        ticks=count()
        self.c.grab.side_effect=lambda:np.full((32,32,3),next(ticks)%255,np.uint8)
        def mock(key,**kwargs):return self.enterContext(patch(key,**kwargs))
        self.patch=mock
        mock('grid_chain.binding',return_value=(self.box,self.data,1))
        mock('grid_scout.layout',return_value=self.data)
        mock('grid_vantage.area',return_value=self.a)
        mock('grid_pickup.deck',return_value=self.a)
        mock('hook_map.index',return_value=[(gh.KEY,2,[93.,90.,720.],[91.,98.,950.])])
        mock('chest_routes.failed',return_value=[])
        mock('grid_grip.fix',side_effect=lambda *a:self.f)
        mock('grid_grip.references',return_value={})
        mock('field_runner.ready',return_value=False)
        mock('prism_task.profile',return_value={})
        mock('prism_task.visible',side_effect=lambda *a:self.held)
        self.detect=mock('grid_catch.aligned',return_value=(959,655))
        self.final=mock('grid_grip.aligned',return_value=(959,655))
        self.carried=mock('grid_grip.carried',return_value=True)
        self.hud=mock('prism_task.hold_controls',return_value=True)
        mock('chest_run.grid_departure',return_value=False)
        mock('grid_catch.words',return_value=[])
        mock('grid_pickup.words',return_value=[])
        mock('grid_catch.same_spot',return_value=True)
        self.meter=mock('grid_core.meters',return_value=12)
        self.after=mock('grid_grip.meters',return_value=11)
        marker=gh.bind(self.at,self.m)[-1]
        d=dict(id=gh.TARGET,index=gs._INDEX,ticket='observe',phase='已看到核心',confirmed_frames=2,
               hook_source='first',solved=False,collected=False,detected=True,revision=st.REV,
               meters=12,position=[self.f.x,self.f.y],angle=self.f.angle,vantage=gv.DIGEST)
        d['checksum']=gp.ct.digest(d)
        st.write_json(self.world/('观察核心-'+gh.TARGET+'.json'),d)
        gh.write(dict(grid=gh.TARGET,phase='已看到核心',setup=gh.KEY,ticket='observe',source='first',
                      marker=marker,landing=[91.,98.],issued='hook',observer=d['checksum']))
        self.c.button.side_effect=self.press

    def press(self,key,on):
        self.assertEqual(key,'L')
        if on:
            self.assertFalse(self.held)
            self.assertEqual(gp.state()['phase'],'抓取待核验')
            self.assertEqual(gp.catch.saved(self.m,self.data)['phase'],'issued')
            self.held=True
            self.f=replace(self.f,x=self.f.x+4.2)

    def go(self,ticket='one'):
        return gp.run(self.c,self.at,self.m,ticket)

    def test_once(self):
        self.go()
        self.assertTrue(gp.complete(self.at,self.m,'one'))
        self.go('redo')
        self.assertFalse(gp.complete(self.at,self.m,'one'))
        self.assertTrue(gp.complete(self.at,self.m,'redo'))
        self.assertEqual(self.c.button.call_args_list,[call('L',True),call('L',False)])
        self.c.tap.assert_not_called()
        self.c.walk.assert_not_called()
        self.assertEqual(st.progress(),{})

    def test_interrupt(self):
        def cut(*args):
            self.press(*args)
            if args[1]:raise Stop('F9')
        self.c.button.side_effect=cut
        with self.assertRaises(Stop):self.go()
        self.assertEqual(outcome('gridpickup',self.m.id,'one',Stop('F9')),'待核验')
        self.go('two')
        self.assertTrue(gp.complete(self.at,self.m,'two'))
        self.assertEqual(self.c.button.call_args_list,[call('L',True),call('L',False)])

    def test_last_frame_after_write(self):
        self.final.side_effect=[(959,655),None]
        with self.assertRaises(Stop):self.go()
        with self.assertRaises(Stop):self.go('two')
        self.c.button.assert_not_called()

    def test_read_only(self):
        result=api.process(self.at,'GridPickup',dict(id=gh.TARGET),threading.Event(),False,None)
        self.assertTrue(result['preview'])
        self.assertEqual(result['inputs'],0)
        self.assertFalse(gp.state())
        for options in (dict(id=gh.TARGET,carry=True),dict(id='SP1'),dict(id=gh.TARGET,commit=1)):
            with self.assertRaises(ValueError):api.prepare(self.at,'GridPickup',options)

    def test_bad_meters(self):
        self.meter.return_value=7
        with self.assertRaises(Stop):self.go()
        self.c.button.assert_not_called()

    def test_gap_before_pickup(self):
        self.a.h[45:47,:]=-1
        with self.assertRaisesRegex(Stop,'支撑'):self.go()
        self.c.button.assert_not_called()

    def test_conflicting_meters(self):
        self.after.side_effect=[11,12]
        with self.assertRaises(Stop):self.go()
        self.assertEqual(gp.state()['phase'],'抓取待核验')
        self.assertFalse(gp.complete(self.at,self.m,'one'))

    def test_missing_meter_then_recover(self):
        self.after.side_effect=[11,None,11,11]
        self.go()
        self.assertEqual(self.after.call_count,4)
        self.assertTrue(gp.complete(self.at,self.m,'one'))

    def test_missing_glass(self):
        self.carried.return_value=False
        with self.assertRaises(Stop):self.go()
        self.assertFalse(gp.complete(self.at,self.m,'one'))

    def test_no_hud(self):
        self.hud.return_value=False
        with self.assertRaises(Stop):self.go()
        self.assertFalse(gp.complete(self.at,self.m,'one'))

    def test_displaced(self):
        def far(*args):
            self.press(*args)
            if args[1]:self.f=replace(self.f,y=self.f.y+2)
        self.c.button.side_effect=far
        with self.assertRaises(Stop):self.go()
        with self.assertRaises(Stop):self.go('two')
        self.assertEqual(self.c.button.call_count,2)

    def test_inconsistent_receipt(self):
        self.go()
        gh.write(dict(gh.saved(),observer='wrong'))
        with self.assertRaises(Stop):self.go('two')
        self.assertEqual(self.c.button.call_count,2)

    def test_missing_pin(self):
        self.go()
        gp.catch.pin(self.m).unlink()
        with self.assertRaises(Stop):self.go('two')
        self.assertEqual(self.c.button.call_count,2)

    def test_pin_only(self):
        self.go()
        (self.world/(gp.NAME+'.json')).unlink()
        self.go('two')
        self.assertEqual(self.c.button.call_count,2)

    def test_view_competition(self):
        with patch('grid_grip.candidate',side_effect=[(960,655),(980,655)]):
            self.assertFalse(gp.centered([None,None],{}))
