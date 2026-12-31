"""Deterministic ground-scene and navigation tests. No game or map required."""
from dataclasses import replace
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from atlas_cv import Fix, Locator
from landmark_memory import describe, same_view
from local_detour import LocalDetour, STEP, direction


def pose(x=0, y=0, angle=0):
    return Fix(x, y, angle, 1.36, 25, .31)


class AppearanceTests(unittest.TestCase):
    def test_dark_scene_brightness_and_moving_hud(self):
        rng = np.random.default_rng(341)
        a = rng.integers(0, 58, (975, 1920, 3), dtype=np.uint8)
        b = a + 18
        b[:, :290] = 255
        b[275:720, 430:780] = 0
        b[:, 1750:] = 0
        self.assertTrue(same_view(describe(a), describe(b)))
        self.assertFalse(same_view(describe(a), describe(rng.permutation(a))))

    def test_no_landmarks_in_hud_or_invalid_frame(self):
        frame = np.zeros((975, 1920, 3), dtype=np.uint8)
        frame[:275, :320] = np.random.default_rng(100).integers(
            0, 255, (275, 320, 3), dtype=np.uint8)
        for bad in (None, frame, frame[100:], frame[:, :960], frame[:, :, 0]):
            self.assertIsNone(describe(bad))
        self.assertFalse(same_view(None, None))

    def test_many_matches_on_just_one_patch_rejected(self):
        rng = np.random.default_rng(30)
        points = rng.uniform(225, 300, (150, 2)).astype(np.float32)
        desc = rng.integers(0, 256, (150, 32), dtype=np.uint8)
        self.assertFalse(same_view((points, desc), (points, desc)))
        points *= 4
        self.assertFalse(same_view((points, desc), (points + 128, desc)))

    def test_stable_emits_only_accepted_frame(self):
        a, b, c = object(), object(), object()
        client = Mock()
        client.grab.side_effect = [a, b, c]
        locator = Locator.__new__(Locator)
        locator.fix = Mock(side_effect=[pose(12), pose(1), pose(2)])
        hook = Mock()
        f = locator.stable(client, on_fix=hook)
        hook.assert_called_once_with(f, c)
        self.assertEqual(client.grab.call_count, 3)


class TrailTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('landmark_memory.describe', side_effect=lambda a: a))
        self.match = self.enterContext(patch('landmark_memory.same_view',
                                             side_effect=lambda x, y: x is not None and x == y))
        self.t = 0.
        self.nav = LocalDetour(lambda: self.t)
        self.p = pose()
        self.nav.see(self.p, 'north')

    def run_steps(self, keys, last='north', angle=0):
        for i, key in enumerate(keys):
            dx, dy = direction(0, key) if key.isupper() else (0, 0)
            end = i == len(keys) - 1
            q = pose(round(self.p.x + dx*STEP), round(self.p.y + dy*STEP), angle if end else 0)
            self.t += 4
            self.nav.see(q, last if end else 'north')
            self.nav.observe(self.p, q, key.upper())
            self.p = q

    def choose(self, allowed=lambda a, b: True):
        return self.nav.choose(self.p, pose(36), allowed, first_keys='WASD')

    def test_prior_blocked_exit_after_recent_hits_expire(self):
        self.run_steps('dSSAAWWDD')
        self.assertTrue(self.nav.loop_exits(self.p))
        self.assertEqual(self.nav.views.recall(self.p, STEP).stalled, ((1., 0.),))
        n = self.match.call_count
        self.assertEqual(self.choose(), 'W')
        # An only exit is never banned permanently by an old failed push.
        self.assertEqual(self.choose(lambda a, b: b[0] > a[0] and abs(b[1]) < .1), 'D')
        self.assertEqual(self.choose(lambda a, b: False), '')
        self.assertEqual(self.match.call_count, n)

    def test_route_with_no_observed_stall(self):
        self.run_steps('SSAAWWDD')
        self.assertEqual(self.choose(), 'D')

    def test_new_traversal_supersedes_failed_attempt(self):
        self.run_steps('dDDSSAAWW')
        self.assertTrue(self.nav.loop_exits(self.p))
        self.assertFalse(self.nav.views.recall(self.p, STEP).stalled)

    def test_overlapping_xy_different_scene_does_not_reuse_exit(self):
        self.run_steps('dSSAAWWDD', last='other floor')
        self.assertFalse(self.nav.loop_exits(self.p))
        self.assertIsNone(self.choose())

    def test_turned_away(self):
        self.run_steps('DDSSAAWW', angle=90)
        self.assertFalse(self.nav.loop_exits(self.p))

    def test_stationary_or_low_feature_frames(self):
        self.run_steps('ddddd')
        self.assertFalse(self.nav.loop_exits(self.p))
        self.run_steps('DDSSAAWW', last=None)
        self.assertFalse(self.nav.loop_exits(self.p))

    def test_no_movement_inferred_between_unpaired_screens(self):
        self.run_steps('d')
        for x in (6, 12, 6, 0):
            self.p = pose(x)
            self.nav.see(self.p, 'north')
        self.assertFalse(self.nav.loop_exits(self.p))
        result = self.nav.views.recall(self.p, STEP)
        self.assertTrue(result.matched)
        self.assertEqual(result.stalled, ((1., 0.),))

    def test_failed_jump_keeps_view_without_adding_walking_edges(self):
        self.run_steps('DDSSAAWW')
        size = len(self.nav.views.frames)
        q = replace(self.p, x=.3)
        self.nav.see(q, 'north')
        self.nav.views.after_jump(self.p, q)
        self.assertTrue(self.nav.loop_exits(q))
        self.assertEqual(len(self.nav.views.frames), size)
        r = replace(q)
        self.nav.see(r, 'different floor')
        self.nav.views.after_jump(q, r)
        self.assertFalse(self.nav.views.frames)

    def test_expiry_loss_of_tracking_and_missing_frame(self):
        self.run_steps('DDSSAAWW')
        self.assertTrue(self.nav.loop_exits(self.p))
        self.t += 90
        self.assertFalse(self.nav.loop_exits(self.p))
        self.nav.see(self.p, 'north')
        self.assertEqual(len(self.nav.views.frames), 1)
        self.nav.observe(self.p, pose(1), 'D')
        self.assertFalse(self.nav.views.frames)
        self.nav.see(self.p, 'north')
        self.nav.see(replace(self.p, count=4), 'north')
        self.assertFalse(self.nav.views.frames)

    def test_visual_memory_never_saved_or_reused_after_restore(self):
        self.run_steps('dSSAAWWDD')
        goal = pose(36)
        data = json.dumps(self.nav.snapshot(self.p, goal, 100))
        self.assertNotIn('north', data)
        self.assertTrue(self.nav.restore(json.loads(data), self.p, goal, 110))
        self.assertFalse(self.nav.loop_exits(self.p))
        self.assertFalse(self.nav.views.frames)


if __name__ == '__main__':
    unittest.main()
