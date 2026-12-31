"""Synthetic world and background driver. No live controls."""
from dataclasses import replace
from pathlib import Path
import threading
import time
from unittest.mock import Mock, patch

import numpy as np
import atlas_job
import atlas_store as store
import chest_run as ch
from client import Stop
import safe_clues
import safe_task
import silver_api
from test_map_fixture import MapCase
import wall_clue as wall
import wall_vision as visual


OBSERVE = wall.observe


class WallClueTests(MapCase):
    def setUp(self):
        super().setUp()
        self.m = replace(self.at.db['LK0001'], id=wall.POINT, x=3685.5, y=526., code='0027', zone='临河区')
        self.at.db[self.m.id] = self.m
        self.enterContext(patch('atlas_store.REV', safe_clues.REVISION))
        self.enterContext(patch('point_import.load_clues', return_value={self.m.id: self.m.code}))
        self.c = Mock(pid=5, hwnd=77)
        self.start = ch.Fix(self.m.x+1, self.m.y+1.6, -44, 1.36, 31, .3)
        self.corner = replace(self.start, x=self.m.x+2.3, y=self.m.y-7.8, angle=-38)
        self.side = replace(self.start, x=self.m.x+5.5, y=self.m.y-12.4, angle=-34)
        self.fix = self.start
        self.c.grab.return_value = object()
        self.enterContext(patch('chest_run.position', side_effect=lambda *a, **kw: self.fix))
        self.enterContext(patch('safe_task.prompt', side_effect=lambda *a: self.fix.distance(self.start) < 2))
        self.enterContext(patch('safe_task.tracked', return_value=True))
        self.enterContext(patch('safe_task.exploring', return_value=True))
        self.enterContext(patch('wall_clue.exploring', return_value=True))
        self.enterContext(patch('field_runner.ready', return_value=False))
        self.enterContext(patch('field_runner.profile', return_value=Path(__file__)))
        self.enterContext(patch('indoor_lock.range_of', return_value=2))
        self.enterContext(patch('chest_run.opening', return_value=True))
        self.vision = self.enterContext(patch('wall_clue.observe', side_effect=lambda *a: self.proof()))

    def proof(self):
        return dict(digits='0027', scores=[.78, .82], boxes=[[500, 350, 704, 428], [502, 353, 705, 429]],
                    interval=.35, observed_at=time.time(), reference_match=True)

    def move_via(self, *fixes):
        it = iter(fixes)
        def move(k, dt):
            self.assertIn(k, ('W', 'WA', 'WD', 'A', 'D', 'SA', 'SD', 'S'))
            self.assertTrue(.14 <= dt <= .96)
            self.fix = next(it)
        self.c.walk.side_effect = move

    def test_preview_is_local_and_has_no_controls(self):
        p = dict(id=self.m.id)
        with patch('silver_api.launch') as launch:
            a = silver_api.process(self.at, 'WallClue', p, threading.Event(), False, None)
            self.assertTrue(a['preview'])
            self.assertFalse(a['solved'])
            self.assertFalse(wall.saved())
            for args in [dict(p, solution='0027'), dict(id='LK0001'), dict(p, commit=1), dict(p, via=[])]:
                with self.assertRaises(ValueError):
                    silver_api.prepare(self.at, 'WallClue', args)
            with self.assertRaises(PermissionError):
                silver_api.process(self.at, 'WallClue', dict(p,commit=True), threading.Event(), False, None)
            launch.assert_not_called()
        for m in (replace(self.m,x=10), replace(self.m,floor='indoor'), replace(self.m,zone='未知')):
            with self.assertRaises(ValueError):
                wall.validate(m)

    def test_at_box_no_steps_no_input_or_rewrite_of_old_pending(self):
        old = self.world/'锁箱任务.json'
        store.write_json(old, dict(target='SP2',phase='待核验'))
        raw = old.read_bytes()
        wall.run(self.c,self.at,self.m,'one')
        self.assertTrue(wall.complete(wall.saved(),'one'))
        self.assertEqual(atlas_job.outcome('wall',self.m.id,'one'),'结束')
        self.assertEqual(atlas_job.outcome('wall',self.m.id,'other'),'目标未达')
        self.assertEqual(store.progress()[self.m.id], '到附近')
        with self.assertRaisesRegex(Stop,'待核验'):
            safe_task.run(self.c,self.at,self.m,'two')
        self.assertEqual(old.read_bytes(), raw)
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_observe_requires_new_consistent_frames(self):
        a = np.zeros((5,5,3),np.uint8)
        b = a.copy()
        b[1,1] = 1
        def read(code):
            return [((370,316,690,430),[(code,.82)]*6)]
        with patch.object(visual,'examine') as ocr, patch.object(wall.time,'monotonic') as clock:
            clock.side_effect = [1.,1.3,1.5]
            self.c.grab.side_effect = [a,a,a]
            ocr.return_value = read('0027')
            self.assertIsNone(OBSERVE(self.c,self.m,self.start))
            clock.side_effect = [2.,2.25]
            self.c.grab.side_effect = [a,b,b]
            value = OBSERVE(self.c,self.m,self.start)
            self.assertTrue(wall._proof(value))
            clock.side_effect = [3.,3.25]
            self.c.grab.side_effect = [a,b]
            ocr.side_effect = [read('0027'),read('0028')]
            with self.assertRaisesRegex(Stop,'冲突'):
                OBSERVE(self.c,self.m,self.start)
            self.c.tap.assert_not_called()

    def test_round_trip_relocates_for_every_step(self):
        self.vision.side_effect = [None,None,self.proof()]
        self.move_via(self.corner,self.side,self.corner,self.start)
        wall.run(self.c,self.at,self.m,'one')
        d = wall.saved()
        self.assertEqual(d['steps'],4)
        self.assertTrue(wall.complete(d,'one'))
        self.assertFalse(d['solved'] or d['interacted'])
        self.c.tap.assert_not_called()

    def test_ambiguous_return_retries_only_observation(self):
        with patch('chest_run.opening',side_effect=[False,True]) as check:
            wall.run(self.c,self.at,self.m,'one')
            self.assertEqual(check.call_count,2)
        self.assertTrue(wall.complete(wall.saved(),'one'))
        with patch('indoor_lock.range_of',side_effect=[2,3]), self.assertRaisesRegex(Stop,'冲突'):
            wall.run(self.c,self.at,self.m,'two')
        self.assertFalse(wall.complete(wall.saved(),'two'))
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_stop_then_resume_with_new_ticket(self):
        self.fix = self.side
        self.c.walk.side_effect = Stop('F9')
        with self.assertRaisesRegex(Stop,'F9'):
            wall.run(self.c,self.at,self.m,'first')
        self.assertEqual(wall.saved()['phase'],'回到箱前')
        self.vision.side_effect = AssertionError('checkpoint should only finish the return')
        self.move_via(self.corner,self.start)
        wall.run(self.c,self.at,self.m,'next')
        self.assertEqual(wall.saved()['resumed_from'],'first')
        self.assertTrue(wall.complete(wall.saved(),'next'))
        self.c.tap.assert_not_called()

    def test_stale_moved_or_malformed_read_is_not_reused(self):
        self.fix = self.side
        self.c.walk.side_effect = Stop('F9')
        with self.assertRaises(Stop):
            wall.run(self.c,self.at,self.m,'first')
        first = wall.saved()
        for change in [dict(pid=108),dict(hwnd=50),dict(at=1),dict(revision='x'),
                       dict(last=[0,0,10]),dict(clue=dict(self.proof(),scores=[1])),
                       dict(clue=dict(self.proof(),observed_at=2)),dict(solved=True)]:
            store.write_json(self.world/wall.FILE,dict(first,**change))
            self.vision.side_effect = Stop('要求新画面')
            with self.assertRaisesRegex(Stop,'要求新画面'):
                wall.run(self.c,self.at,self.m,'second')
        self.c.tap.assert_not_called()

    def test_missed_read_is_not_arrival(self):
        self.fix = replace(self.start,angle=80)
        self.vision.side_effect = [None]
        wall.run(self.c,self.at,self.m,'one')
        self.assertEqual(atlas_job.outcome('wall',self.m.id,'one'),'目标未达')
        self.assertEqual(wall.saved()['phase'],'墙面未核实')
        self.c.walk.assert_not_called()
        self.c.tap.assert_not_called()

    def test_does_not_walk_after_conflict_stall_or_pending(self):
        self.vision.side_effect = [dict(self.proof(),digits='0028',reference_match=False),None]
        wall.run(self.c,self.at,self.m,'one')
        self.assertEqual(wall.saved()['phase'],'线索冲突')
        self.c.walk.assert_not_called()
        with self.assertRaisesRegex(Stop,'受阻'):
            wall.run(self.c,self.at,self.m,'two')
        store.mark(self.m.id,'待核验')
        with self.assertRaisesRegex(Stop,'核验'):
            wall.run(self.c,self.at,self.m,'three')
        self.assertEqual(self.c.walk.call_count,1)
        self.c.tap.assert_not_called()

    def test_safe_never_unlocks_from_saved_survey(self):
        self.fix = self.side
        self.c.walk.side_effect = Stop('F9')
        with self.assertRaises(Stop):
            wall.run(self.c,self.at,self.m,'first')
        self.vision.side_effect = Stop('必须重新读墙')
        with self.assertRaisesRegex(Stop,'必须重新读墙'):
            safe_task.run(self.c,self.at,self.m,'second')
        self.c.tap.assert_not_called()

    def test_safe_with_fresh_read_only_counts_verified_receipt(self):
        with patch('safe_task.turn', return_value={'晶体':20,'盎司':4000}) as turn:
            safe_task.run(self.c,self.at,self.m,'one')
        self.c.tap.assert_called_once_with('F')
        self.assertEqual(turn.call_args.args[1], '0027')
        self.assertEqual(store.progress()[self.m.id],'已确认')

    def test_wall_ui_routes_only_selected_lock(self):
        self.prepare_ui()
        import atlas_ui as ui
        root = ui.tk.Tk()
        root.withdraw()
        try:
            app = ui.App(root)
            app.selected = self.m
            app.describe()
            self.assertEqual(app.wallbar.winfo_manager(), 'pack')
            with patch('atlas_ui.launch') as go, patch.object(app, 'poll'):
                app.run('wall')
                go.assert_called_once_with('wall', self.m.id, [])
        finally:
            root.destroy()
