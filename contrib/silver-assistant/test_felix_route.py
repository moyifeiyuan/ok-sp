"""Offline corridor checkpoints, location drift, release guards and reward gating."""
from dataclasses import replace
from unittest.mock import Mock,patch
from test_map_fixture import MapCase
from client import Stop
from vision import Word
import atlas_store as st
import chest_run as ch
import felix_route as fr
import safe_task as sf

class Corridor(MapCase):
    def setUp(self):
        super().setUp()
        self.m=replace(self.at.db['LK0001'],id=fr.ID,x=3712,y=1064.5)
        self.at.db[fr.ID]=self.m
        self.c=Mock()
        self.start=replace(ch.point(3667,1042),angle=-178)
        self.land=replace(ch.point(*fr.LAND),angle=-178)
        self.enterContext(patch.object(fr,'ready',return_value=False))
        self.enterContext(patch.object(fr,'exploring',return_value=True))
        self.enterContext(patch.object(fr,'words',return_value=[]))
        self.enterContext(patch.object(fr,'same_spot',return_value=True))
        self.enterContext(patch.object(fr.prism,'hook_text',return_value=True))
        self.hook=self.enterContext(patch.object(fr.prism,'hook_at',return_value=(881,125)))
        self.pos=self.enterContext(patch.object(fr,'position',return_value=self.start))

    def test_one_hook_and_two_readbacks(self):
        self.hook.side_effect=[(881,125)]*3+[None]
        self.pos.side_effect=[self.start,self.start,self.land,self.land]
        self.assertEqual(fr.latch(self.c,{},'sample'),self.land)
        self.c.tap.assert_called_once_with('F',.135)
        self.assertEqual(fr.state()['stage'],'已到露台')

    def test_no_tap_for_competing_prompt(self):
        with patch.object(fr,'words',return_value=[Word('调查',900,525)]):
            with self.assertRaises(Stop):fr.latch(self.c,{},'sample')
        self.c.tap.assert_not_called()
        self.assertFalse(fr.state())

    def test_no_tap_for_camera_drift(self):
        self.hook.side_effect=[(930,125),(890,125)]
        with self.assertRaises(Stop):fr.latch(self.c,{},'sample')
        self.c.tap.assert_not_called()

    def test_interrupted_transition_stays_pending(self):
        self.c.tap.side_effect=Stop('F9')
        with self.assertRaises(Stop):fr.latch(self.c,{},'sample')
        self.assertEqual(fr.state()['stage'],'登台待核验')
        with self.assertRaises(Stop):fr.climb(self.c,'next')
        self.c.tap.assert_called_once()
        self.c.walk.assert_not_called()

    def test_lost_landing(self):
        with self.assertRaises(Stop):fr.latch(self.c,{},'sample')
        self.assertEqual(fr.state()['stage'],'登台待核验')
        self.c.tap.assert_called_once()
        with patch.object(fr,'step_over') as jump:
            with self.assertRaises(Stop):fr.cross(self.c,'sample')
            jump.assert_not_called()

    def test_window_requires_same_landing(self):
        fr.stamp('a','已到露台',self.land)
        with patch.object(fr,'step_over') as jump:
            with self.assertRaises(Stop):fr.cross(self.c,'other')
            with self.assertRaises(Stop):fr.cross(self.c,'a')
            jump.assert_not_called()
        self.c.walk.assert_not_called()

    def test_no_reopen_or_route_for_unresolved(self):
        st.mark(fr.ID,'待核验')
        with self.assertRaises(Stop):fr.approach(self.c,self.m,'sample')
        with self.assertRaises(Stop):fr.leave(self.c,'sample')
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_indoor_skips_ground_hook(self):
        self.pos.return_value=ch.point(3698,1086)
        with patch.object(sf,'tracked',return_value=True),patch.object(fr,'corridor',return_value=ch.point(3709,1066)):
            fr.approach(self.c,self.m,'indoor')
        self.assertEqual(fr.state()['stage'],'已到走廊')
        self.c.tap.assert_not_called()

    def test_same_job_receipt_rejoins_patrol(self):
        st.mark(fr.ID,'已确认')
        st.write_json(st.WORLD/'开箱记录.json',{fr.ID:{'ticket':'sample','晶体':20,'盎司':4000}})
        fr.stamp('sample','已到走廊',ch.point(3709,1066))
        report=dict(goal=2,ticket='sample',opened=[],pending=fr.ID,safes=True)
        ch.settle_safe(self.m,report)
        self.assertEqual(report['corridor_job'],'sample')
        with patch.object(fr,'leave',return_value=ch.point(*fr.GUIDE)) as leave:
            ch.resume_position(self.c,self.at,report)
            leave.assert_called_once_with(self.c,'sample')
        self.assertNotIn('corridor_job',report)
        self.assertEqual(report['opened'],[fr.ID])

    def test_turn_step_bound(self):
        self.pos.return_value=ch.point(3708,1084)
        with self.assertRaises(Stop):fr.navigate(self.c,[(3710,1078)],fr.room)
        self.assertLessEqual(self.c.walk.call_count,3)
        self.c.tap.assert_not_called()
