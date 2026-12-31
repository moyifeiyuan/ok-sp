"""Delivery with simulated sensors, real closed-loop controller and file checkpoints."""
from dataclasses import replace
from unittest.mock import patch,call
import json
import threading
import numpy as np
import atlas_store as st
import grid_lane as gl
import grid_scout as gs
import grid_catch as catch
from atlas_job import outcome
import test_grid_catch as fixture
import silver_api as api
from client import Stop


class DeliveryTests(fixture.CatchFixture):
    def setUp(self):
        super().setUp()
        self.info['points']['seated']=[120,101,118]
        st.write_json(self.path,dict(revision=st.REV,schema=1,grids={self.m.id:self.info}))
        import hashlib
        self.enterContext(patch.object(gs,'_INDEX',hashlib.sha256(self.path.read_bytes()).hexdigest()))
        free=np.ones((120,120),bool)
        self.area=gl.gc.Chart(np.zeros(free.shape,np.int16),free,free,~free,[120,100],60,7,.512)
        self.enterContext(patch('grid_carry.chart',return_value=self.area))
        self.enterContext(patch('grid_grip.fix',side_effect=lambda *a:self.f))
        self.enterContext(patch('grid_grip.meters',side_effect=lambda *a:round(self.f.distance(self.m)/2.56)))
        self.enterContext(patch('grid_delivery.words',return_value=[]))
        self.signal=self.enterContext(patch('grid_signal.inspect',return_value='shield_absent'))
        self.speed=6.
        self.goal=(120,108.68)
        self.pause=-1
        self.attach=True
        self.c._move.side_effect=self.move

    def move(self,key,sec,check,period):
        journal=catch.saved(self.m,self.info)['delivery']
        self.assertEqual(journal['action'],[key,sec])
        self.assertEqual(gs.record()['phase'],'搬运待核验')
        self.assertTrue(check(self.c.grab()))
        dx,dy=gl.direction(self.f.angle+45*gs.KEYS.index(key))
        self.f=replace(self.f,x=self.f.x+dx*self.speed*sec,y=self.f.y+dy*self.speed*sec)
        if self.attach and np.hypot(self.f.x-self.goal[0],self.f.y-self.goal[1])<=1.55:
            self.held=False
        if journal['steps']==self.pause:raise Stop('F9')

    def deliver(self,ticket='one'):
        return gs.run(self.c,self.at,self.m,ticket,grip=True,carry=True)

    def test_delivery_resume_no_second_press_or_progress(self):
        self.pause=3
        with self.assertRaisesRegex(Stop,'F9'):self.deliver()
        self.assertEqual(outcome('gridscout',self.m.id,'one'),'待核验')
        with self.assertRaises(Stop):self.attempt()
        self.deliver('two')
        d=gs.record()
        self.assertTrue(d['delivered'] and d['recovered'])
        self.assertEqual(outcome('gridscout',self.m.id,'two'),'结束')
        self.assertEqual(d['carry_steps'],self.c._move.call_count)
        self.assertEqual(self.c.button.call_args_list,[call('L',True),call('L',False)])
        self.c.tap.assert_not_called()
        self.assertFalse(st.progress() or d['solved'] or d['collected'])

    def test_still_held_not_complete(self):
        self.attach=False
        with self.assertRaisesRegex(Stop,'未吸附'):self.deliver()
        n=self.c._move.call_count
        self.assertFalse(gs.complete(gs.record(),self.m.id,'one'))
        with self.assertRaises(Stop):self.deliver('two')
        self.assertEqual(n,self.c._move.call_count)
        self.assertTrue(self.held)

    def test_mismatched_screen_after_release_no_repeat(self):
        self.signal.return_value='barrier_active'
        with self.assertRaisesRegex(Stop,'尚未确认'):self.deliver()
        self.assertEqual(self.signal.call_count,5)
        self.assertEqual(outcome('gridscout',self.m.id,'one'),'待核验')
        n=self.c._move.call_count
        self.signal.return_value='shield_absent'
        self.deliver('two')
        self.assertEqual(n,self.c._move.call_count)
        self.assertEqual(self.c.button.call_count,2)

    def test_resume_after_teleport_rejected(self):
        self.pause=2
        with self.assertRaises(Stop):self.deliver()
        self.f=replace(self.f,x=125)
        with self.assertRaisesRegex(Stop,'位置异常'):self.deliver('two')
        self.assertEqual(self.c._move.call_count,2)

    def test_no_safe_lane_no_grip(self):
        self.area.ray[:,58:60]=False
        with self.assertRaises(Stop):self.deliver()
        self.c.button.assert_not_called()

    def test_stuck_is_bounded(self):
        self.speed=0
        with self.assertRaises(Stop):self.deliver()
        self.assertLessEqual(self.c._move.call_count,6)
        self.assertFalse(gs.complete(gs.record(),self.m.id,'one'))

    def test_preview_cannot_control(self):
        args=dict(id=self.m.id,grip=True,carry=True)
        for value in (1,False,None):
            with self.assertRaises(ValueError):api.prepare(self.at,'GridScout',dict(args,grip=value))
        with patch('silver_api.launch',side_effect=AssertionError),patch('grid_chain.guidance',return_value=None):
            preview=api.process(self.at,'GridScout',args,threading.Event(),False,None)
            self.assertEqual(preview['delivery']['inputs'],0)
            with self.assertRaises(PermissionError):
                api.process(self.at,'GridScout',dict(args,commit=True),threading.Event(),False,None)

    def test_screen_switch_after_journaling_blocks_press(self):
        with patch('grid_grip.aligned',side_effect=[(960,650),None]):
            with self.assertRaisesRegex(Stop,'记录后场景变化'):self.deliver()
        self.c.button.assert_not_called()
        self.assertEqual(outcome('gridscout',self.m.id,'one'),'待核验')
        with self.assertRaises(Stop):self.deliver('two')
        self.c.button.assert_not_called()

    def test_corrupt_resume_cannot_issue_a_step(self):
        self.pause=1
        with self.assertRaises(Stop):self.deliver()
        saved=catch.saved(self.m,self.info)
        saved['delivery']['action']=['F',2]
        st.write_json(catch.pin(self.m),saved)
        with self.assertRaisesRegex(Stop,'上次移动记录无效'):self.deliver('two')
        self.assertEqual(self.c._move.call_count,1)
        self.c.tap.assert_not_called()

    def test_held_but_hud_missing_then_recovers(self):
        import grid_delivery
        self.held=True
        with patch('grid_grip.meters',side_effect=[None,10,10]):
            state,f=grid_delivery.observe(self.c,self.m,self.info,self.box,{})
        self.assertEqual(state,'holding')
        self.assertEqual(self.c.grab.call_count,4)
        self.c._move.assert_not_called()
        with patch('grid_grip.meters',return_value=None):
            with self.assertRaises(Stop):grid_delivery.observe(self.c,self.m,self.info,self.box,{})
        self.c._move.assert_not_called()

    def test_payload_uncertainty_and_diagonal_corner(self):
        p=gl.cell(self.area,120,86)
        x,y=p
        self.area.free[x+1,y-15]=False
        safe=self.area.corridor(0,-15,[])[0]
        self.assertTrue(safe[p])
        self.assertFalse(gl.Lane(self.info,[],0).valid[p])
        safe=self.area.feet.copy()
        safe[x+1,y]=False
        self.assertFalse(gl.clear(self.area,safe,120,86,120.512,86.512))

    def test_unexpected_heading_change_does_not_move(self):
        self.pause=1
        with self.assertRaises(Stop):self.deliver()
        self.f=replace(self.f,angle=48)
        with self.assertRaisesRegex(Stop,'视角偏离'):self.deliver('two')
        self.assertEqual(self.c._move.call_count,1)
