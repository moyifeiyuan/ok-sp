"""Gate tests with synthetic geometry and synthetic frames, never use a live window."""
import threading
from dataclasses import replace
from unittest.mock import Mock,patch
import numpy as np
import cv2
from test_map_fixture import MapCase
import chest_run as ch
import gate_route as gate
from silver_api import process


class DoorTest(MapCase):
    def setUp(self):
        super().setUp()
        self.m=self.at.db['BX0104']
        self.f=replace(ch.point(125,101),count=19,error=.36)
        self.row=dict(instance=14,yaw=0,points=dict(gate=[125,103,20]),at=[114,114])
        self.entries={'GT0001':self.row}
        self.enterContext(patch.object(gate,'index',return_value=self.entries))

    def test_crossing_is_segment_specific(self):
        self.assertTrue(gate.crossing(self.row,self.f,self.m))
        self.assertFalse(gate.crossing(self.row,self.f,ch.point(155,109)))
        self.assertFalse(gate.crossing(self.row,self.f,ch.point(125,96)))
        self.assertFalse(gate.crossing(self.row,self.f,ch.point(125,103)))
        self.assertFalse(gate.crossing(self.row,replace(self.f,y=90),self.m))
        self.assertTrue(gate.crossing(dict(self.row,yaw=-90),replace(self.f,x=123),ch.point(130,101)))

    def test_data_is_advisory_only(self):
        c=Mock()
        self.assertIsNone(gate.barrier(c,self.f,self.m))
        self.assertIsNone(gate.barrier(c,replace(self.f,count=8),self.m,stalled=True))
        self.assertEqual(gate.barrier(c,self.f,self.m,stalled=True)['id'],'GT0001')
        self.entries['copy']=self.row
        self.assertIsNone(gate.barrier(c,self.f,self.m,stalled=True))
        c.grab.assert_not_called()

    def test_near_multiple_openings_never_choose_an_arbitrary_gate_to_reroute(self):
        self.entries['other']=dict(self.row,points=dict(gate=[126,104,20]))
        d=dict(mode='walk',target=self.m.id,steps=0)
        c=Mock()
        with self.assertRaisesRegex(ch.Blocked,'多处门洞'):
            ch.check_gate(c,self.f,ch.point(125,107),replace(self.m,y=231),d)
        self.assertIsNone(d['gate']['center'])
        self.assertFalse(ch.paths.failed())
        c.walk.assert_not_called()

    def test_api_read_only(self):
        with patch('silver_api.launch') as start:
            data=process(self.at,'Puzzle',dict(id='GT0001'),threading.Event(),False,None)
        self.assertFalse(data['puzzle']['gate_layout']['verified'])
        self.assertFalse(data['puzzle']['gate_layout']['chest_linked'])
        self.assertFalse(data['puzzle']['auto_solve'])
        start.assert_not_called()

    def test_direction_stalled_stop_before_jump(self):
        c=Mock()
        d=dict(mode='walk',target=self.m.id,steps=0)
        with patch('field_runner.ready',return_value=False),patch.object(ch,'position',return_value=self.f), \
                patch.object(ch,'step_over') as jump,patch('nav_observe.before'),patch('nav_observe.finish'):
            with self.assertRaisesRegex(ch.Blocked,'门洞方向位移不足'):
                ch.travel(c,self.m,self.f,d)
        self.assertEqual(d['steps'],1)
        self.assertFalse(d['gate']['solved'])
        c.walk.assert_called_once()
        jump.assert_not_called()
        c.tap.assert_not_called()
        self.assertFalse(ch.paths.failed())

    def test_near_target_across_panel_cannot_finish_walk_or_take_prompt(self):
        m=replace(self.m,y=105)
        c=Mock()
        d=dict(mode='walk',target=m.id,steps=0)
        with patch.object(ch,'prompt',return_value=True):
            with self.assertRaisesRegex(ch.Blocked,'通行状态未核实'):
                ch.follow(c,m,self.f,d,[m])
        self.assertEqual(d['steps'],0)
        self.assertFalse(d['gate']['passage_verified'])
        self.assertFalse(ch.opening(c,m,self.f))
        c.walk.assert_not_called()
        c.tap.assert_not_called()
        c.grab.assert_not_called()

    def test_walk_near_radius_does_not_skip_the_gate(self):
        import atlas_walk as walk
        from client import Stop
        m=replace(self.m,y=105)
        c=Mock()
        d=dict(mode='walk',target=m.id,steps=0)
        with patch.object(ch,'position',return_value=self.f),patch.object(walk,'inspect_stop',
                return_value=self.f),patch.object(walk,'fine_step',return_value=self.f) as step, \
                patch.object(walk,'mark') as mark,patch('field_runner.ready'):
            d['observation']=None
            self.assertIn('通行状态未核实',walk.navigate(c,self.at,m,d))
            self.assertEqual(d['phase'],'受阻')
            loc=Mock()
            loc.stable.return_value=self.f
            with self.assertRaisesRegex(Stop,'通行状态未核实'):
                walk.go(c,m,loc)
            step.assert_not_called()
            mark.assert_not_called()
        c.walk.assert_not_called()

    def test_near_gate_is_not_an_infinite_wall(self):
        self.assertIsNone(gate.barrier(Mock(),self.f,replace(self.m,y=99)))
        self.assertIsNone(gate.barrier(Mock(),replace(self.f,x=134),replace(self.m,x=134,y=106)))
        self.assertIsNone(gate.barrier(Mock(),self.f,replace(self.m,y=103)))

    def test_follow_existing_bend_not_initial_bearing(self):
        c=Mock()
        d=dict(mode='walk',target=self.m.id,steps=0)
        bend=replace(self.f,x=145)
        end=replace(self.f,y=125)
        with patch.object(ch,'itinerary',return_value=[bend,self.m]),patch('field_runner.ready',return_value=False), \
                patch.object(ch,'position',side_effect=[bend,end]),patch('nav_observe.before'),patch('nav_observe.finish'):
            self.assertEqual(ch.travel(c,self.m,self.f,d),end)
        self.assertNotIn('gate',d)

    def test_no_persistent_block_for_distant_route(self):
        c=Mock()
        d=dict(mode='walk',target=self.m.id,steps=0,reroutes=0)
        m=replace(self.m,y=261)
        with patch.object(ch,'itinerary',return_value=[m]),patch.object(ch,'planned',return_value=[]) as plan, \
                patch('field_runner.ready',return_value=False),patch.object(ch,'position',return_value=self.f), \
                patch('nav_observe.before'),patch('nav_observe.finish'):
            with self.assertRaises(ch.Blocked):ch.travel(c,m,self.f,d)
        self.assertEqual(plan.call_args.args[-1],[dict(x=125,y=103,radius=10)])
        self.assertEqual(d['reroutes'],1)
        self.assertFalse(ch.paths.failed())

    def test_bars_require_consistent_crops_and_fresh_frames(self):
        a=np.random.default_rng(912).integers(0,256,(1080,1920,3),dtype=np.uint8)
        ref=cv2.cvtColor(cv2.resize(a[100:965,160:1760],(960,519)),cv2.COLOR_BGR2GRAY)[63:400,75:244]
        self.assertIsNotNone(gate._bars(a,ref))
        b=a.copy()
        b[595:780,:680]=0
        self.assertIsNone(gate._bars(b,ref))
        c=Mock()
        with patch.object(gate,'_pose',return_value=('test','dummy')),patch.object(gate,'_read',return_value=cv2.imencode('.png',ref)[1].tobytes()), \
                patch('ash_flow.locator') as loc:
            loc.return_value.fix.return_value=self.f
            c.grab.side_effect=[a,a.copy()]
            self.assertIsNone(gate.bars_visible(c,self.f))
            c.grab.side_effect=[a,b,a,b]
            self.assertIsNone(gate.bars_visible(c,self.f))
            b=a.copy()
            b[558:612,920:950]=0
            c.grab.side_effect=[a,b]
            self.assertEqual(gate.bars_visible(c,self.f),[1.,1.])

    def test_survey_hints_are_not_proof(self):
        import gate_view
        c=Mock()
        m=replace(self.at.db['GT0001'],id='SP3555')
        self.entries[m.id]=self.row
        with patch('ash_flow.reliable',return_value=self.f),patch.object(gate,'bars_visible',return_value=None):
            result=gate_view.run(c,m,False)
        self.assertFalse(result['bars_matched'])
        self.assertFalse(result['passage_verified'])
        self.assertFalse(result['solved'])
        self.assertIsNone(result['aligned'])
        self.assertEqual(result['hints']['gate']['turn_degrees'],-180.)
        c.swivel.assert_not_called()
        c.tap.assert_not_called()

    def test_survey_rechecks_position(self):
        from client import Stop
        with patch('ash_flow.reliable',side_effect=[self.f,replace(self.f,x=130)]):
            with self.assertRaisesRegex(Stop,'发生变化'):
                gate.survey(Mock(),self.at.db['GT0001'])

    def test_perspective_match_needs_distributed_texture(self):
        rng=np.random.default_rng(177)
        ref=cv2.resize(rng.integers(0,256,(113,56),dtype=np.uint8),(169,337))
        src=np.float32([[0,0],[168,0],[168,336],[0,336]])
        dst=np.float32([[71,106],[203,73],[204,376],[70,340]])
        h=cv2.getPerspectiveTransform(src,dst)
        img=cv2.warpPerspective(ref,h,(363,460))
        corners,score=gate._warped(img,ref)
        self.assertGreater(score,.8)
        self.assertLess(np.max(np.abs(np.reshape(corners,(4,2))-dst)),2)
        img[205:]=0
        self.assertIsNone(gate._warped(img,ref))

    def test_partial_view_resets_streak(self):
        a=np.zeros((1080,1920,3),np.uint8)
        ref=np.zeros((337,169),np.uint8)
        c=Mock()
        valid=((0.,0.),.93)
        with patch.object(gate,'_pose',return_value=('test','dummy')),patch('ash_flow.locator') as loc, \
                patch.object(gate,'_read',return_value=cv2.imencode('.png',ref)[1].tobytes()), \
                patch.object(gate,'_bars',side_effect=[valid,None,valid,valid]):
            c.grab.side_effect=[a,a+1,a+2,a+3]
            loc.return_value.fix.return_value=self.f
            self.assertEqual(gate.bars_visible(c,self.f),[.93,.93])
            self.assertEqual(c.grab.call_count,4)
