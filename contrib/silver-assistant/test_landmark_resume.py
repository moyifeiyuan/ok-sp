"""Offline tests for local landmark hand-off. No keyboard, desktop or game."""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from atlas_cv import Fix
from landmark_memory import MAX_AGE, MAX_VIEWS
from landmark_resume import LandmarkCache
from local_detour import LocalDetour, STEP


def pose(x=120, y=120, a=0):
    return Fix(x, y, a, 1.36, 30, .2)


def synthetic(seed):
    rng = np.random.default_rng(seed)
    xy = rng.uniform([420, 70], [800, 405], size=(240, 2)).astype(np.float32)
    return xy, rng.integers(0, 256, (240, 32), dtype=np.uint8)


class Resume(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('landmark_memory.describe', side_effect=synthetic))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.client = SimpleNamespace(hwnd=23, pid=45)
        self.clock = 100.
        self.p = pose()
        self.goal = pose(156)
        self.nav = LocalDetour(lambda: self.clock)
        self.nav.see(self.p, 1)
        self.cache = self.make()

    def make(self, rev='r', mode='chest', **kwargs):
        client = SimpleNamespace(**{**vars(self.client), **kwargs})
        return LandmarkCache(self.root, rev, client, mode)

    def move(self, key, x, y, seed):
        q = pose(x, y)
        self.clock += 1
        self.nav.see(q, seed)
        self.nav.observe(self.p, q, key)
        self.p = q

    def save(self):
        data = dict(self.nav.snapshot(self.p, self.goal, self.clock), target='box')
        self.assertTrue(self.cache.save(self.nav, self.p, data))
        return json.loads(json.dumps(data))

    def start(self):
        self.move('D', 120, 120, 1)
        return self.save()

    def resume(self, data, p=None, seed=1, seconds=3, cache=None,
               goal=None, target='box'):
        p = p or self.p
        nav = LocalDetour(lambda: self.clock+seconds)
        nav.see(p, seed)
        status = (cache or self.make()).resume(nav, p, goal or self.goal,
                                               target, data, self.clock+seconds)
        return status, nav

    def test_rebind_after_json_round_trip_and_no_implicit_link(self):
        data = self.start()
        state, nav = self.resume(data)
        self.assertEqual(state, 'aligned')
        self.assertTrue(nav.hits)
        self.assertEqual(len(nav.views.frames), 3)
        self.assertIsNone(nav.views.frames[-2].step)
        self.assertIs(data['visual'], True)
        self.assertNotIn('地标', json.dumps(data))
        self.assertNotIn(synthetic(1)[1].tobytes()[:32], self.cache._slot(0).read_bytes())

    def test_scene_change_no_wall_or_synthetic_shortcut(self):
        data = self.start()
        for p, seed in [(pose(), 8), (pose(a=64), 1), (pose(125), 1)]:
            state, nav = self.resume(data, p, seed)
            self.assertEqual(state, 'landmarks')
            self.assertFalse(nav.hits)
            self.assertFalse(nav.revisit(p))
            self.assertIsNone(nav.choose(p, self.goal, lambda *_: True))
            self.assertIsNone(nav.views.frames[-2].step)

    def test_inactive_memory_needs_independent_view_and_motion(self):
        self.move('D', 120, 120, 1)
        self.move('S', 120, 126, 2)
        self.move('S', 120, 132, 3)
        data = self.save()
        for seed in [1, 25]:
            q = pose(121, 132)
            state, nav = self.resume(data, q, 4)
            self.assertEqual(state, 'landmarks')
            r = pose()
            nav.see(r, seed)
            nav.observe(q, r, 'W')
            result = nav.views.recall(r, STEP)
            self.assertEqual(result.matched, seed == 1)
            self.assertEqual(bool(result.stalled), seed == 1)
            self.assertEqual(bool(result.exits), seed == 1)

    def test_wrong_scope_rejected(self):
        data = self.start()
        for kw in [dict(pid=12), dict(hwnd=31), dict(mode='hunt'), dict(rev='old'),
                   dict(pid=0), dict(hwnd=None), dict(rev='unconfigured')]:
            self.assertEqual(self.resume(data, cache=self.make(**kw))[0], 'none')
        for kw in [dict(target='other'), dict(goal=pose(158)), dict(seconds=MAX_AGE),
                   dict(seconds=-1), dict(p=pose(126)), dict(p=replace(pose(),count=3))]:
            self.assertEqual(self.resume(data, **kw)[0], 'none')

    def test_bad_checkpoint_and_missing_or_changed_content(self):
        data = self.start()
        for field, bad in [('visual', False), ('stamp', self.clock-2),
                           ('trail', [[1, 2]]), ('at', [121, 120]), ('at', [1])]:
            self.assertEqual(self.resume(dict(data, **{field:bad}))[0], 'none')
        for file in [self.cache.path, self.cache._slot(1)]:
            blob = file.read_bytes()
            for bad in (b'', blob[:15], blob + bytes(66000), bytes([blob[0]^1])+blob[1:]):
                file.write_bytes(bad)
                state, nav = self.resume(data)
                self.assertEqual(state, 'none')
                self.assertFalse(nav.hits)
                self.assertEqual(len(nav.views.frames), 1)
            file.unlink()
            self.assertEqual(self.resume(data)[0], 'none')
            file.write_bytes(blob)

    def test_redacted_bad_slot_swap(self):
        data = self.start()
        self.cache._slot(1).write_bytes(self.cache._slot(0).read_bytes())
        self.assertEqual(self.resume(data)[0], 'none')

    def test_age_does_not_reset_on_resume(self):
        self.clock += MAX_AGE-3
        data = self.start()
        _, nav = self.resume(data, seconds=5)
        self.assertEqual(len(nav.views.frames), 2)
        self.assertFalse(nav.revisit(self.p))

    def test_limited_slots_and_incremental_writes(self):
        for i in range(MAX_VIEWS + 4):
            self.move('A', 120, 120, i+1)
        self.save()
        self.assertEqual(len(list(self.cache.dir.glob('v*.bin'))), MAX_VIEWS)
        initial = self.cache.written
        self.move('A', 120, 120, 100)
        data = self.save()
        self.assertLess(self.cache.written, initial/10)
        self.assertEqual(len(list(self.cache.dir.glob('v*.bin'))), MAX_VIEWS)
        self.assertEqual(self.resume(data, seed=100)[0], 'aligned')

    def test_expired_files_removed_on_next_use(self):
        import os
        self.start()
        for p in self.cache.dir.glob('*.bin'):
            os.utime(p, (10, 10))
        self.make()
        self.assertFalse(list(self.cache.dir.glob('*.bin')))

    def test_io_failure_leaves_normal_checkpoint(self):
        self.move('D', 120, 120, 1)
        data = self.nav.snapshot(self.p, self.goal, self.clock)
        with patch('landmark_resume._put', side_effect=OSError):
            self.assertFalse(self.cache.save(self.nav, self.p, data))
        self.assertIs(data['visual'], False)
        self.assertTrue(data['hits'])

    def test_follow_rechecks_scene_before_any_walk(self):
        import chest_run as ch
        data = self.start()
        target = SimpleNamespace(x=156, y=120, id='box', item='chest_white', walkable=True)
        report = dict(leg=[156, 120], local_detour=data, trail=[[120, 120]], steps=1)
        c = Mock(hwnd=23, pid=45)
        checked = []
        def position(client, old, *, walk_only=False, on_fix=None):
            if not checked:
                c.walk.assert_not_called()
                self.assertTrue(walk_only)
            q = self.goal if checked else self.p
            checked.append(q)
            on_fix(q, 1)
            return q
        with (patch.object(ch, 'DATA', self.root), patch('atlas_store.REV', 'r'),
              patch.object(ch, 'position', side_effect=position),
              patch.object(ch, 'checkpoint'), patch.object(ch, 'log_step'),
              patch('nav_observe.before', return_value=None), patch('field_runner.ready', return_value=False),
              patch('chest_run.time.time', return_value=self.clock+2)):
            ch.follow(c, target, self.p, report, [target])
        self.assertEqual(len(checked), 2)
        self.assertTrue(any('已复核断点画面' in call.args[0] for call in c.log.call_args_list))
        c.tap.assert_not_called()


if __name__ == '__main__':
    unittest.main()
