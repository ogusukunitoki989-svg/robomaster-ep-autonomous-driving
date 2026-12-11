"""Offline lane-estimator sanity checks, not real-world validation."""
import unittest
import cv2
import numpy as np
from lane_follow_vision import LaneDetector, crossing_candidates, select_crossing_for_preview


def track():
    image = np.zeros((360, 640, 3), np.uint8)
    image[:] = (180, 50, 10)  # blue outside
    image[:, 180:460] = (180, 180, 180)  # gray road
    image[:, 175:185] = (0, 220, 220)
    image[:, 455:465] = (0, 220, 220)
    return image


class LaneVisionTests(unittest.TestCase):
    def test_crossing_route_choice_needs_multiple_supported_options(self):
        pairs = [(220, 30, 170), (250, 32, 172), (280, 34, 174),
                 (220, 400, 560), (250, 402, 562), (280, 404, 564)]
        right = select_crossing_for_preview(pairs, 640, 'right')
        left = select_crossing_for_preview(pairs, 640, 'left')
        self.assertTrue(all(a > 300 for _, a, _ in right))
        self.assertTrue(all(a < 100 for _, a, _ in left))
        self.assertIsNone(select_crossing_for_preview(pairs[:3], 640, 'right'))
        self.assertIsNone(select_crossing_for_preview([(291, 82, 567)], 640, 'right'))

    def test_crossing_paint_can_be_shown_but_not_used_to_drive(self):
        image = track()
        image[:, 315:325] = (0, 220, 220)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, np.array([17, 65, 65], np.uint8),
                             np.array([42, 255, 255], np.uint8))
        blue = cv2.inRange(hsv, np.array([85, 70, 30], np.uint8),
                           np.array([135, 255, 255], np.uint8))
        candidates = crossing_candidates(yellow, blue)
        self.assertGreaterEqual(len(candidates), 3)
        self.assertTrue(all(left < 200 and right > 440 for _, left, right in candidates))
        result = LaneDetector(stable_frames=1).analyze(image)
        self.assertFalse(result.valid)
        self.assertIsNone(result.error)

    def test_requires_stability_and_reports_center(self):
        detector = LaneDetector()
        self.assertFalse(detector.analyze(track()).valid)
        self.assertFalse(detector.analyze(track()).valid)
        result = detector.analyze(track())
        self.assertTrue(result.valid)
        self.assertAlmostEqual(result.error, 0.0, delta=.01)

    def test_missing_edge_stops_and_resets_history(self):
        detector = LaneDetector()
        for _ in range(3):
            detector.analyze(track())
        image = track()
        image[:, 455:465] = (180, 50, 10)
        result = detector.analyze(image)
        self.assertFalse(result.valid)
        self.assertIsNone(result.error)
        self.assertFalse(detector.analyze(track()).valid)

    def test_short_same_route_dropout_holds_only_two_frames(self):
        detector = LaneDetector()
        for _ in range(3):
            result = detector.analyze(track(), route_policy='straight_left')
        self.assertTrue(result.valid)

        missing = track()
        missing[210:330, 175:185] = (180, 50, 10)
        missing[210:330, 455:465] = (180, 50, 10)
        first = detector.analyze(missing, route_policy='straight_left')
        second = detector.analyze(missing, route_policy='straight_left')
        third = detector.analyze(missing, route_policy='straight_left')
        self.assertFalse(first.valid)
        self.assertEqual(first.reason.split(':')[0], 'temporal hold 1/2')
        self.assertIsNotNone(first.error)
        self.assertEqual(second.reason.split(':')[0], 'temporal hold 2/2')
        self.assertIsNone(third.error)
        self.assertFalse(third.reason.startswith('temporal hold'))

    def test_two_plausible_tracks_are_ambiguous(self):
        image = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        for left, right in ((30, 250), (390, 610)):
            image[:, left:right] = (180, 180, 180)
            image[:, left:left+8] = (0, 220, 220)
            image[:, right-8:right] = (0, 220, 220)
        detector = LaneDetector(stable_frames=1)
        self.assertFalse(detector.analyze(image).valid)

    def test_missing_far_segment_is_not_drivable(self):
        image = track()
        image[215:255, 455:465] = (180, 50, 10)
        result = LaneDetector(stable_frames=1).analyze(image)
        self.assertFalse(result.valid)
        self.assertTrue(result.sharp_turn)

    def test_lateral_offset_has_expected_sign(self):
        image = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        image[:, 240:520] = (180, 180, 180)
        image[:, 235:245] = (0, 220, 220)
        image[:, 515:525] = (0, 220, 220)
        result = LaneDetector(stable_frames=1).analyze(image)
        self.assertTrue(result.valid)
        self.assertGreater(result.error, 0)


if __name__ == '__main__':
    unittest.main()
