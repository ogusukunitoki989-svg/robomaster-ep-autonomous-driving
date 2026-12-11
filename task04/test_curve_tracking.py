"""Offline curve tracking checks; no SDK session or robot motion."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from continuous_follow import ContinuousFollower
from curve_tracking import CurveTracker, sample_path
from track_drive import parse_args


def lane(centers=(.5, .5, .5), **kwargs):
    values = dict(centers=centers, error=0., heading=0., curvature=0., valid=True,
                  confidence=1., reason='candidate only', junction=False,
                  sharp_turn=False, overlay=np.zeros((720, 1280, 3), np.uint8))
    values.update(kwargs)
    return SimpleNamespace(**values)


class CurveTests(unittest.TestCase):
    pose = (-16., 0., -16., 0.)
    odometry = (0., 0., 0.)

    def test_image_curve_steers_left_straight_and_right(self):
        for centers, sign in (((.3, .4, .5), -1), ((.5, .5, .5), 0),
                              ((.7, .6, .5), 1)):
            tracker = CurveTracker()
            command = tracker.observe(lane(centers), self.pose, self.odometry, 1)
            self.assertIsNotNone(command)
            self.assertEqual(np.sign(command.turn(.1)), sign)
            self.assertIsNone(command.curvature)  # not invented metric geometry
            self.assertLessEqual(command.speed_limit, .20)

    def test_image_target_rolls_without_stopping(self):
        tracker = CurveTracker()
        controller = ContinuousFollower(speed=.1, path_tracker=tracker)
        for i in range(20):
            now = 1+i*.05
            centers = (.5-i*.003, .5-i*.0015, .5)
            chassis, _ = controller.update(now, self.pose, self.odometry, lane(centers),
                                           now, start=i == 0, stationary=True)
            self.assertEqual(controller.state, 'FOLLOW')
            self.assertGreater(chassis[0], 0)
        self.assertLess(chassis[2], 0)
        self.assertLess(tracker.target_pixel[0], .5)
        self.assertEqual(controller.update(2.1, self.pose, self.odometry, lane(),
                                          2.1, stop=True)[0], (0, 0, 0))
        self.assertIsNone(tracker.target_pixel)

    def test_unavailable_curve_brakes_instead_of_silent_legacy_fallback(self):
        controller = ContinuousFollower(path_tracker=CurveTracker())
        controller.update(1, self.pose, self.odometry, lane(), 1, start=True, stationary=True)
        chassis, _ = controller.update(1.1, self.pose, self.odometry, lane(centers=()), 1.1)
        self.assertEqual(controller.state, 'BRAKE')
        self.assertEqual(chassis, (0, 0, 0))

    def test_metric_path_passes_body_origin_and_three_points(self):
        points = np.array([[.17, .02], [.27, .04], [.37, .08]])
        samples = sample_path(points)
        self.assertTrue(np.allclose(samples[0], [0, 0]))
        for point in points:
            self.assertLess(np.min(np.linalg.norm(samples-point, axis=1)), 1e-8)
        self.assertIsNone(sample_path([[.2, 0], [.2, .1], [.4, .1]]))

    def test_ground_requires_calibration(self):
        with self.assertRaises(ValueError):
            CurveTracker('ground')
        with self.assertRaises(SystemExit):
            parse_args(['--tracking-mode', 'ground'])
        self.assertEqual(parse_args([]).tracking_mode, 'image')
        self.assertEqual(parse_args(['--tracking-mode', 'legacy']).tracking_mode, 'legacy')

    def test_ground_pursuit_updates_from_odometry_and_expires(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'measured_test_fixture.json'
            path.write_text(json.dumps(dict(image_to_ground=[[0, -1/720, 1],
                [.5/1280, 0, -.25], [0, 0, 1]], image_size=[1280, 720],
                pitch_deg=-16, error_scale_m=.25)), encoding='utf-8')
            tracker = CurveTracker('ground', path)
            command = tracker.observe(lane((.4, .4, .4)), self.pose, self.odometry, 1)
            self.assertLess(command.curvature, 0)
            self.assertAlmostEqual(command.turn(.1), 2*command.turn(.05))
            previous = command.curvature
            command = tracker.current(self.pose, (.05, 0, 0), 1.1)
            self.assertIsNotNone(command)
            self.assertNotEqual(command.curvature, previous)
            self.assertIsNone(tracker.current(self.pose, (.05, 0, 0), 2.6))
            self.assertIsNone(tracker.observe(lane(), (-14, 0, -14, 0), self.odometry, 3))
            wrong_size = lane(overlay=np.zeros((360, 640, 3), np.uint8))
            self.assertIsNone(tracker.observe(wrong_size, self.pose, self.odometry, 3.1))


if __name__ == '__main__':
    unittest.main()
