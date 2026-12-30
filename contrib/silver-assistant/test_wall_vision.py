"""Pure wall recognition checks. No game assets."""
import unittest
import numpy as np
from wall_vision import candidate, repeated, examine


class WallReadTests(unittest.TestCase):
    box = (450, 398, 730, 510)

    def test_no_reference_or_mapping_is_needed(self):
        for label in ("0007", "8273", "1400"):
            hit = candidate([(self.box, [(label, .85)] * 6)])
            self.assertEqual(hit['digits'], label)

    def test_wrong_crop_and_ambiguous_readings(self):
        ok = [("0007", .85)] * 6
        for values in (
            [], ok[:-1], [("007", .98)] * 6, [("o007", .93)] * 6,
            [("０007", .91)] * 6, [("0007", .66)] * 6,
            [("0007", .48)] + ok[1:], [("0007", float('nan'))] + ok[1:],
            [("0001", .98)] + ok[1:],
        ):
            self.assertIsNone(candidate([(self.box, values)]))
        self.assertIsNone(candidate([(self.box, ok), ((760, 400, 1020, 515), ok)]))
        self.assertFalse(examine(None))
        self.assertFalse(examine(np.zeros((900, 1600, 3), np.uint8)))
        self.assertFalse(examine(np.zeros((1080, 1920, 3), np.uint8)))

    def test_pair_needs_fresh_matching_views_of_same_place(self):
        first = dict(digits="0123", time=7., rect=self.box, image="a")
        fresh = dict(first, time=8., image="b", rect=(454, 397, 733, 514))
        self.assertTrue(repeated(first, fresh))
        for change in (
            dict(time=7.), dict(time=6.5), dict(time=15.), dict(image="a"),
            dict(rect=(645, 411, 960, 522)), dict(digits="0124"),
        ):
            self.assertFalse(repeated(first, {**fresh, **change}))
