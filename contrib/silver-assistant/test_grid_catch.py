"""Exercise the optional pickup on a synthetic client, including an interrupted press."""
from dataclasses import replace
from unittest.mock import call,patch
import threading
import grid_catch as catch
import grid_scout as gs
import atlas_store as st
import silver_api as api
from atlas_job import outcome
from client import Stop
import test_grid_scout as fixture


class CatchFixture(fixture.ScoutFixture):
    def setUp(self):
        super().setUp()
        self.f=replace(self.f,y=86)
        self.held=False
        self.meters.return_value=10
        self.box=self.at.db['BX0104']
        for key,value in [('grid_chain.binding',(self.box,self.info,123)),('grid_grip.fix',self.f),
                          ('grid_grip.references',{}),('prism_task.profile',{}),('grid_grip.meters',10),
                          ('grid_grip.carried',True),('prism_task.hold_controls',True),
                          ('chest_run.grid_departure',False),('grid_catch.words',[]),
                          ('grid_catch.aligned',(960,650)),('grid_grip.aligned',(960,650)),
                          ('grid_catch.same_spot',True)]:
            self.enterContext(patch(key,return_value=value))
        self.enterContext(patch('prism_task.visible',side_effect=lambda *a:self.held))
        def press(key,down):
            self.assertEqual(key,'L')
            if down:
                self.assertEqual(catch.saved(self.m,self.info)['phase'],'issued')
                self.assertEqual(gs.record()['phase'],'抓取待核验')
                self.held=True
        self.c.button.side_effect=press

    def attempt(self,ticket='one'):
        return gs.run(self.c,self.at,self.m,ticket,grip=True)


class CatchTests(CatchFixture):
    def test_confirm_then_only_verify(self):
        self.attempt()
        self.assertEqual(outcome('gridscout',self.m.id,'one'),'结束')
        self.assertFalse(gs.record()['recovered'])
        self.attempt('two')
        d=gs.record()
        self.assertTrue(d['recovered'] and gs.complete(d,self.m.id,'two'))
        self.assertEqual(d['source'],'one')
        self.assertEqual(self.c.button.call_args_list,[call('L',True),call('L',False)])
        self.assertFalse(d['solved'] or d['collected'] or st.progress())
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_interrupted_press_released_and_never_reissued(self):
        self.c.button.side_effect=[Stop('F9'),None]
        with self.assertRaises(Stop):self.attempt()
        self.assertEqual(outcome('gridscout',self.m.id,'one'),'待核验')
        with self.assertRaises(Stop):self.attempt('two')
        with self.assertRaises(Stop):gs.run(self.c,self.at,self.m,'three')
        self.held=True
        self.attempt('four')
        self.assertEqual(self.c.button.call_args_list,[call('L',True),call('L',False)])
        self.c.walk.assert_not_called()

    def test_invalid_record_blocks_retry(self):
        catch.pin(self.m).write_text('{',encoding='utf8')
        with self.assertRaises(Stop):self.attempt()
        self.c.begin.assert_not_called()

    def test_scene_change_stops_before_press(self):
        with patch('grid_grip.aligned',return_value=None):
            with self.assertRaises(Stop):self.attempt()
        self.c.button.assert_not_called()
        self.assertFalse(catch.pin(self.m).exists())

    def test_already_holding_never_presses(self):
        self.held=True
        with self.assertRaises(Stop):self.attempt()
        self.c.button.assert_not_called()

    def test_preview_and_control_boundary(self):
        def preview(**kwargs):
            return api.process(self.at,'GridScout',dict(id=self.m.id,grip=True,**kwargs),threading.Event(),False,None)
        with patch('silver_api.launch',side_effect=AssertionError),patch('grid_chain.guidance',return_value=None):
            self.assertTrue(preview()['grip_configured'])
            with self.assertRaises(PermissionError):preview(commit=True)
            self.attempt()
            self.assertTrue(preview()['verify_only'])
            with self.assertRaises(ValueError):
                api.prepare(self.at,'GridScout',dict(id=self.m.id,grip=1))
