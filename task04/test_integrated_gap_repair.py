"""Offline checks for current-frame gap repair in lane following."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from lane_follow_vision import LaneDetector
from experimental_drive import Follow
from test_lane_follow_vision import track
from track_mask_processing import repair_curve_gaps


class IntegratedGapRepairTests(unittest.TestCase):
    def test_user_curve_repair_is_used_for_curved_near_gap(self):
        image = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        near_row = int(image.shape[0]*LaneDetector.ROWS[-1])
        for y in range(360):
            shift = int(0.0015 * (y-260)**2)
            left, right = 180+shift, 460+shift
            image[y, left:right] = (180, 180, 180)
            image[y, left-5:left+5] = (0, 220, 220)
            image[y, right-5:right+5] = (0, 220, 220)
            if near_row-6 <= y < near_row+7:
                image[y, right-5:right+5] = (180, 50, 10)
        detector = LaneDetector(stable_frames=3)
        with patch('lane_follow_vision.repair_curve_gaps', wraps=repair_curve_gaps) as curve:
            results = [detector.analyze(image, route_policy='straight_left') for _ in range(3)]
        self.assertGreater(curve.call_count, 0)
        self.assertEqual([result.valid for result in results], [False, False, True])
        self.assertTrue(results[-1].reason.startswith('repaired gap:'))

    def test_short_gap_at_near_scan_row_is_repaired_after_stability(self):
        image = track()
        near_row = int(image.shape[0]*LaneDetector.ROWS[-1])
        image[near_row-5:near_row+6, 455:465] = (180, 50, 10)
        detector = LaneDetector(stable_frames=3)
        results = [detector.analyze(image, route_policy='straight_left') for _ in range(3)]
        self.assertEqual([r.valid for r in results], [False, False, True])
        self.assertTrue(results[-1].reason.startswith('repaired gap:'))
        self.assertAlmostEqual(results[-1].error, 0.0, delta=.03)

    def test_missing_entire_boundary_is_not_inferred(self):
        image = track()
        image[:, 455:465] = (180, 50, 10)
        result = LaneDetector(stable_frames=1).analyze(image, route_policy='straight_left')
        self.assertFalse(result.valid)
        self.assertIsNone(result.error)

    def test_repaired_track_is_speed_limited(self):
        follow = Follow(enabled=True)
        follow.armed = True
        result = SimpleNamespace(valid=True, error=0.0, sharp_turn=False,
                                 confidence=1.0, junction=False,
                                 reason='repaired gap: candidate only')
        speed = follow.update(set(), result, 1.0, True)
        self.assertLessEqual(speed[0], 0.03)

    def test_repaired_track_waits_for_stability(self):
        follow = Follow(enabled=True)
        follow.armed = True
        result = SimpleNamespace(valid=False, error=0.0, sharp_turn=False,
                                 confidence=1.0, junction=False,
                                 reason='repaired gap: candidate pending stability')
        self.assertEqual(follow.update(set(), result, 1.0, True), (0.0, 0.0, 0.0))
        self.assertTrue(follow.armed)

    def test_curved_track_with_one_internal_gap_is_interpolated(self):
        image = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        for y in range(360):
            shift = int(0.0015 * (y-260)**2)
            left, right = 180+shift, 460+shift
            image[y, left:right] = (180, 180, 180)
            image[y, left-5:left+5] = (0, 220, 220)
            image[y, right-5:right+5] = (0, 220, 220)
            if 249 <= y < 273:
                image[y, right-5:right+5] = (180, 50, 10)
        result = LaneDetector(stable_frames=1).analyze(image, route_policy='straight_left')
        self.assertTrue(result.valid, result.reason)
        self.assertTrue(result.reason.startswith('interpolated gap:'))
        self.assertLess(abs(result.error), .1)

    def test_interpolated_track_waits_until_stable(self):
        follow = Follow(enabled=True)
        follow.armed = True
        candidate = SimpleNamespace(valid=False, error=0.0, sharp_turn=False,
                                    confidence=1.0, junction=False,
                                    reason='interpolated gap: candidate pending stability')
        self.assertEqual(follow.update(set(), candidate, 1.0, True), (0, 0, 0))
        self.assertTrue(follow.armed)


if __name__ == '__main__':
    unittest.main()
