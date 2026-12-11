"""Boundary-direction and limited gimbal-pan regressions; no robot access."""
import unittest
from types import SimpleNamespace

import cv2
import numpy as np
from boundary_bend import estimate_boundary_bend, BoundaryPan
from continuous_follow import ContinuousFollower
from curve_tracking import CurveTracker


def paint(left_bend, right_bend, width=640, height=360):
    mask = np.zeros((height, width), np.uint8)
    ys = np.arange(int(height*.60), int(height*.86)+1)
    s = (ys[-1]-ys)/(ys[-1]-ys[0])
    left = width*(.22-.04*s+left_bend*.09*s*s)
    right = width*(.75-.15*s+right_bend*.09*s*s)
    for xs in (left, right):
        cv2.polylines(mask, [np.column_stack((xs, ys)).astype(np.int32)], False, 255,
                      max(5, int(width*.01)))
    indices = (0, len(ys)//2, len(ys)-1)
    return mask, [(int(ys[i]), left[i], right[i]) for i in indices]


class BoundaryBendTests(unittest.TestCase):
    def test_two_curves_left_and_right_at_both_resolutions(self):
        for w, h in ((640, 360), (1280, 720)):
            for sign in (-1, 1):
                mask, anchors = paint(sign, sign, w, h)
                direction, strength = estimate_boundary_bend(mask, anchors)
                self.assertEqual(direction, sign)
                self.assertGreater(strength, .2)

    def test_tilted_straight_disagreeing_or_missing_edges_do_not_pan(self):
        for left, right in ((0, 0), (-1, 1)):
            self.assertEqual(estimate_boundary_bend(*paint(left, right))[0], 0)
        mask, anchors = paint(-1, -1)
        mask[:, 320:] = 0
        self.assertEqual(estimate_boundary_bend(mask, anchors)[0], 0)

    def test_pan_confirmation_rate_limit_expiry_and_reset(self):
        pan = BoundaryPan()
        for i in range(2):
            pan.observe(-1, 1., 1+i*.05)
            self.assertEqual(pan.step(1+i*.05), 0)
        pan.observe(-1, 1., 1.1)
        self.assertAlmostEqual(pan.step(1.1), -.6)
        for i in range(20):
            now = 1.15+i*.05
            pan.observe(-1, 1., now)
            self.assertLessEqual(abs(pan.step(now)), 5)
        before = pan.target
        self.assertGreater(pan.step(3), before)
        pan.reset()
        self.assertEqual(pan.target, 0)

    def test_following_pans_toward_boundary_bend_without_search_or_body_turn_confusion(self):
        for sign in (-1, 1):
            tracker = CurveTracker()
            controller = ContinuousFollower(.1, path_tracker=tracker)
            pose = (-16., 0., -16., 0.)
            result = SimpleNamespace(valid=True, error=0., confidence=1., reason='candidate only',
                heading=0., curvature=0., centers=(.5, .5, .5), junction=False, sharp_turn=False,
                boundary_bend=sign, boundary_bend_strength=1.)
            for i in range(10):
                now = 1+i*.05
                chassis, gimbal = controller.update(now, pose, (0, 0, 0), result, now,
                    start=i == 0, stationary=True)
                self.assertEqual(controller.state, 'FOLLOW')
                self.assertGreater(chassis[0], 0)
            self.assertEqual(np.sign(gimbal[1]), sign)
            self.assertLessEqual(abs(controller.boundary_pan.target), 5)
            # Pixel target at image center with panned camera is NOT body-straight.
            command = tracker.observe(result, (-16, sign*4, -16, sign*4), (0, 0, 0), 2)
            self.assertEqual(np.sign(command.yaw), sign)
            controller.stop()
            self.assertEqual(controller.boundary_pan.target, 0)


if __name__ == '__main__':
    unittest.main()
