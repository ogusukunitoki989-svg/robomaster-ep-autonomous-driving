"""Offline checks for three scan rows and route selection."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from lane_follow_vision import LaneDetector
from test_lane_follow_vision import track


class ThreePointVisionTests(unittest.TestCase):
    def test_three_control_centers_are_drawn_and_valid(self):
        detector = LaneDetector(stable_frames=1)
        self.assertEqual(detector.ROWS, (.63, .73, .83))
        self.assertEqual([int(360*y) for y in detector.ROWS], [226, 262, 298])
        with patch('lane_follow_vision.cv2.circle', wraps=cv2.circle) as draw:
            result = detector.analyze(track(), route_policy='straight_left')
        centers = [call.args[1] for call in draw.call_args_list
                   if call.args[3] == (0, 255, 0)]
        self.assertTrue(result.valid, result.reason)
        self.assertEqual(len(centers), 3)
        self.assertEqual([p[1] for p in centers], [int(360*y) for y in detector.ROWS])

    def test_junction_policies_choose_left_and_right(self):
        image = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        for left, right in ((40, 260), (380, 600)):
            image[:, left:right] = (180, 180, 180)
            image[:, left-5:left+5] = (0, 220, 220)
            image[:, right-5:right+5] = (0, 220, 220)
        start = LaneDetector(stable_frames=1).analyze(image, route_policy='start_left')
        straight = LaneDetector(stable_frames=1).analyze(image, route_policy='straight_left')
        finish = LaneDetector(stable_frames=1).analyze(image, route_policy='finish_right')
        self.assertTrue(start.valid and start.junction)
        self.assertTrue(straight.valid and straight.junction)
        self.assertTrue(finish.valid and finish.junction)
        self.assertLess(start.error, 0)
        self.assertLess(straight.error, 0)
        self.assertGreater(finish.error, 0)

    def test_missing_middle_needs_auxiliary_original_support(self):
        image = track()
        image[249:273, 455:465] = (180, 50, 10)
        image[237:246, 455:465] = (180, 50, 10)
        result = LaneDetector(stable_frames=1).analyze(image, route_policy='straight_left')
        self.assertFalse(result.valid)
        self.assertIsNone(result.error)

    def test_normal_route_prefers_forward_corridor_over_left_branch(self):
        image = np.full((360, 640, 3), (180, 50, 10), np.uint8)
        for left, right in ((40, 220), (250, 400)):
            image[:, left:right] = (180, 180, 180)
            image[:, left-5:left+5] = (0, 220, 220)
            image[:, right-5:right+5] = (0, 220, 220)
        result = LaneDetector(stable_frames=1).analyze(image, route_policy='straight_left')
        self.assertTrue(result.valid and result.junction)
        self.assertGreater(result.error, 0)


if __name__ == '__main__':
    unittest.main()
