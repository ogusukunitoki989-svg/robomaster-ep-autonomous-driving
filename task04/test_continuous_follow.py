"""Offline sequence tests for the final live controller; no robot connection."""
import unittest
import math
from types import SimpleNamespace
from unittest.mock import Mock
from continuous_follow import ContinuousFollower
from track_drive import StopFeedback, RoutePolicy, parse_args, send_gimbal_speed


def lane(error=.1, valid=True, reason='candidate only', **fields):
    values = dict(error=error, valid=valid, reason=reason, confidence=1.,
                  heading=0., curvature=0., sharp_turn=False, junction=False)
    values.update(fields)
    return SimpleNamespace(**values)


class ContinuousTests(unittest.TestCase):
    pose = (-16., 0., -16., 0.)
    odometry = (0., 0., 0.)

    def tick(self, controller, now, result=None, **kwargs):
        return controller.update(now, kwargs.pop('pose', self.pose),
                                 kwargs.pop('odometry', self.odometry), result,
                                 kwargs.pop('image_time', now), **kwargs)

    def running(self):
        controller = ContinuousFollower()
        self.tick(controller, 1, lane(), start=True, stationary=True)
        self.assertEqual(controller.state, 'FOLLOW')
        return controller

    def test_r_latches_running_and_space_clears_it(self):
        controller = self.running()
        for index in range(1, 31):
            chassis, _ = self.tick(controller, 1+index*.05, lane())
            self.assertGreater(chassis[0], 0)
        self.assertEqual(chassis[0], .30)
        self.assertEqual(self.tick(controller, 2.6, lane(), stop=True)[0], (0, 0, 0))
        self.assertFalse(controller.active)
        self.assertEqual(self.tick(controller, 2.7, lane())[0], (0, 0, 0))

    def test_single_edge_with_forward_camera_does_not_need_yaw_calibration(self):
        controller = self.running()
        chassis, _ = self.tick(controller, 1.1, lane(valid=False, reason='single-edge estimate: 4/12'))
        self.assertGreater(chassis[0], 0)
        self.assertLessEqual(chassis[0], .08)
        self.assertEqual(controller.state, 'FOLLOW')

    def test_brief_dropouts_keep_driving_and_live_image_recovers(self):
        controller = self.running()
        for i in range(1, 10):
            chassis, _ = self.tick(controller, 1+i*.05, lane(error=None, valid=False))
            self.assertEqual(controller.state, 'COAST')
            self.assertGreater(chassis[0], 0)
            self.assertLessEqual(chassis[0], .12)
        chassis, _ = self.tick(controller, 1.6, lane())
        self.assertEqual(controller.state, 'FOLLOW')
        self.assertGreater(chassis[0], 0)

    def test_memory_is_bounded_by_time_and_travel(self):
        for now, odometry in ((2.6, self.odometry), (1.1, (.2, 0, 0)), (1.1, (0, 0, 20))):
            controller = self.running()
            chassis, _ = self.tick(controller, now, lane(error=None, valid=False), odometry=odometry)
            self.assertEqual(chassis, (0, 0, 0))
            self.assertEqual(controller.state, 'BRAKE')

    def test_scan_requires_stationary_and_locks_first_double_edge_frame(self):
        controller = self.running()
        self.tick(controller, 3, lane(error=None, valid=False))
        for now in (3.1, 3.2):
            chassis, gimbal = self.tick(controller, now, None, stationary=False)
            self.assertEqual(chassis, (0, 0, 0))
            self.assertEqual(gimbal, (0, 0))
        self.tick(controller, 3.3, None, stationary=True)
        self.tick(controller, 3.5, None, stationary=True)
        self.assertEqual(controller.state, 'SEARCH')
        chassis, gimbal = self.tick(controller, 3.6, lane(valid=False), stationary=True,
                                    pose=(-16, 18, -16, 18))
        self.assertEqual(controller.state, 'ALIGN_PATH')
        self.assertEqual(chassis, (0, 0, 0))
        self.assertEqual(gimbal, (0, 0))
        self.assertAlmostEqual(controller.target_body_yaw, 18)

    def test_align_path_turns_body_then_resumes_with_forward_view(self):
        controller = self.running()
        controller.state = 'SEARCH'
        self.tick(controller, 1.1, lane(), stationary=True, pose=(-16, 18, -16, 18))
        chassis, _ = self.tick(controller, 1.2, lane(), pose=(-16, 18, -16, 18))
        self.assertEqual(chassis[0], 0)
        self.assertGreater(chassis[2], 0)
        self.tick(controller, 2, lane(), pose=(-16, 0, -16, 18), odometry=(0, 0, 18))
        self.assertEqual(controller.state, 'FOLLOW')
        self.assertGreater(self.tick(controller, 2.1, lane(), pose=(-16, 0, -16, 18),
                                     odometry=(0, 0, 18))[0][0], 0)

    def test_camera_drift_realigns_without_clearing_start(self):
        controller = self.running()
        chassis, _ = self.tick(controller, 1.1, lane(), pose=(-16, 9, -16, 9))
        self.assertGreater(chassis[0], 0)
        self.assertEqual(controller.state, 'FOLLOW')
        chassis, _ = self.tick(controller, 1.55, lane(), pose=(-16, 9, -16, 9))
        self.assertEqual(chassis, (0, 0, 0))
        self.assertTrue(controller.active)
        self.assertEqual(controller.state, 'ALIGN_VIEW')
        chassis, gimbal = self.tick(controller, 1.6, lane(), stationary=False, pose=(-16, 9, -16, 9))
        self.assertEqual(gimbal, (0, 0))
        chassis, gimbal = self.tick(controller, 1.7, lane(), stationary=True, pose=(-16, 9, -16, 9))
        self.assertLess(gimbal[1], 0)
        self.assertGreater(self.tick(controller, 1.9, lane(), stationary=True)[0][0], 0)

    def test_speed_changes_are_ramped_when_vision_quality_alternates(self):
        controller = self.running()
        for i in range(30):
            self.tick(controller, 1.05+i*.05, lane())
        old = controller.output
        for i in range(40):
            candidate = (lane() if i % 2 else
                         lane(valid=False, reason='single-edge estimate: 1/12'))
            current, _ = self.tick(controller, 2.55+i*.05, candidate)
            self.assertGreater(current[0], 0)
            self.assertLessEqual(abs(current[0]-old[0]), .040001)
            self.assertLessEqual(abs(current[2]-old[2]), 3.50001)
            old = current

    def test_camera_wobble_does_not_trigger_brake_on_one_frame(self):
        controller = self.running()
        for i, yaw in enumerate((6.2, 5.7, -6.3, -5.9, 6.1, 5.8)):
            chassis, _ = self.tick(controller, 1.05+i*.05, lane(), pose=(-16, yaw, -16, yaw))
            self.assertGreater(chassis[0], 0)
            self.assertEqual(controller.state, 'FOLLOW')

    def test_search_does_not_restart_for_false_encoder_stillness(self):
        controller = self.running()
        controller._begin_search(2, self.odometry)
        for i in range(10):
            chassis, _ = self.tick(controller, 2.05+i*.05, None, stationary=False,
                                   pose=(-16-i*.5, 0, -16-i*.5, 0))
            self.assertEqual(controller.state, 'SEARCH')
            self.assertEqual(chassis, (0, 0, 0))
        self.tick(controller, 2.6, None, stationary=False, odometry=(.03, 0, 0))
        self.assertEqual(controller.state, 'BRAKE')

    def test_found_frame_handoff_bridges_missing_next_frames(self):
        controller = self.running()
        controller._begin_search(2, self.odometry)
        self.tick(controller, 2.1, lane(valid=False), stationary=True)
        self.assertEqual(controller.state, 'ALIGN_PATH')
        chassis, _ = self.tick(controller, 2.15, lane(error=None, valid=False))
        self.assertEqual(controller.state, 'FOLLOW')
        self.assertGreater(chassis[0], 0)
        for i in range(10):
            chassis, _ = self.tick(controller, 2.2+i*.05, lane(error=None, valid=False))
            self.assertGreater(chassis[0], 0)
            self.assertEqual(controller.state, 'COAST')

    def test_no_new_frame_holds_output_without_accelerating(self):
        controller = self.running()
        before = controller.output
        after, _ = self.tick(controller, 1.04, None, image_time=1)
        self.assertEqual(before, after)

    def test_stale_feedback_stops_then_auto_resumes_within_two_seconds(self):
        controller = self.running()
        self.assertEqual(self.tick(controller, 1.4, None, image_time=1)[0], (0, 0, 0))
        self.assertTrue(controller.active)
        self.assertGreater(self.tick(controller, 1.5, lane())[0][0], 0)
        self.tick(controller, 2, None, image_time=1)
        self.tick(controller, 4.1, None, image_time=1)
        self.assertFalse(controller.active)

    def test_focus_loss_and_ambiguous_junction_do_not_coast(self):
        controller = self.running()
        self.assertEqual(self.tick(controller, 1.1, lane(), focused=False)[0], (0, 0, 0))
        self.assertFalse(controller.active)
        controller = self.running()
        self.tick(controller, 1.1, lane(error=None, valid=False, reason='junction ambiguous'))
        self.assertEqual(controller.state, 'BRAKE')

    def test_finite_scan_stops_if_no_lane_appears(self):
        controller = self.running()
        controller._begin_search(2)
        now = 2
        for pitch, yaw in controller.waypoints:
            now += .1
            self.tick(controller, now, None, stationary=True, pose=(pitch, yaw, pitch, yaw))
        self.assertFalse(controller.active)
        self.assertEqual(controller.output, (0, 0, 0))

    def test_long_search_never_requests_forward_probe(self):
        controller = self.running()
        controller._begin_search(2, self.odometry)
        now = 2
        for pitch, yaw in controller.waypoints:
            now += .8
            chassis, _ = self.tick(controller, now, lane(error=None, valid=False),
                                   stationary=True, pose=(pitch, yaw, pitch, yaw))
            self.assertEqual(chassis, (0, 0, 0))
            self.assertIn(controller.state, ('SEARCH', 'STOPPED'))
        self.assertGreater(now-2, 6)
        self.assertFalse(controller.active)
        self.assertEqual(self.tick(controller, now+.1, lane(error=None, valid=False))[0],
                         (0, 0, 0))

    def test_stop_feedback_accepts_static_encoder_noise_but_not_movement(self):
        feedback = StopFeedback()
        motion = Mock()
        motion.diagnostic_sample.return_value = ((9, -7, 3, 4), 0., .02, .02)
        for i in range(8):
            confirmed = feedback.update(1+i*.05, (0, 0, 0), motion)
        self.assertTrue(confirmed)
        self.assertFalse(feedback.update(1.5, (.05, 0, 0), motion))

    def test_route_and_cli_preserve_expected_controls(self):
        policy = RoutePolicy()
        self.assertEqual(policy.mode, 'start_left')
        policy.observe(lane(junction=True))
        for _ in range(5):
            policy.observe(lane())
        self.assertEqual(policy.mode, 'straight_left')
        policy.finish_right()
        self.assertEqual(policy.mode, 'finish_right')
        self.assertEqual(parse_args(['--drive', '--robot-ip', '192.168.43.14']).speed, .3)

    def test_small_tracking_pan_does_not_stop_on_each_bend(self):
        controller = self.running()
        chassis, gimbal = self.tick(controller, 1.1, lane(), pose=(-16, 4, -16, 4))
        self.assertGreater(chassis[0], 0)
        self.assertLess(gimbal[1], 0)
        self.assertEqual(controller.state, 'FOLLOW')

    def pitch_trial(self, rows):
        controller = self.running()
        candidate = lane(valid=False, reason='single-edge estimate: 1/12', boundary_rows=rows)
        for now in (1.1, 1.2, 1.3):
            chassis, gimbal = self.tick(controller, now, candidate)
            self.assertGreater(chassis[0], 0)
            self.assertEqual(controller.state, 'FOLLOW')
        self.assertIsNotNone(controller.pitch_trial)
        return controller, candidate, gimbal

    def test_missing_far_rows_trials_up_and_locks_better_view(self):
        controller, _, gimbal = self.pitch_trial((1, 2))
        self.assertEqual(controller.pitch, -15)
        self.assertGreater(gimbal[0], 0)
        improved = lane(boundary_rows=(0, 1, 2))
        pose = (-15, 0, -15, 0)
        self.tick(controller, 1.4, improved, pose=pose)
        self.tick(controller, 1.6, improved, pose=pose)
        self.assertIsNone(controller.pitch_trial)
        self.assertEqual(controller.pitch, -15)
        self.assertEqual(controller.pitch_status, 'LOCK: BETTER VIEW')

    def test_missing_near_rows_trials_down_and_reverts_no_gain(self):
        controller, candidate, gimbal = self.pitch_trial((0, 1))
        self.assertEqual(controller.pitch, -17)
        self.assertLess(gimbal[0], 0)
        pose = (-17, 0, -17, 0)
        self.tick(controller, 1.4, candidate, pose=pose)
        self.tick(controller, 1.6, candidate, pose=pose)
        self.assertEqual(controller.pitch, -16)
        self.assertIsNone(controller.pitch_trial)
        self.assertGreater(controller.pitch_next_trial, 6)

    def test_complete_lane_holds_pitch_without_sweeping(self):
        controller = self.running()
        for index in range(20):
            _, gimbal = self.tick(controller, 1.1+index*.05,
                                  lane(boundary_rows=(0, 1, 2)))
            self.assertEqual(gimbal[0], 0)
        self.assertEqual(controller.pitch, -16)
        self.assertIsNone(controller.pitch_trial)

    def test_pitch_trial_timeout_and_space_clear_adjustment(self):
        controller, candidate, _ = self.pitch_trial((1, 2))
        self.tick(controller, 3, candidate)
        self.assertEqual(controller.pitch, -16)
        self.assertIsNone(controller.pitch_trial)
        controller, candidate, _ = self.pitch_trial((1, 2))
        chassis, gimbal = self.tick(controller, 1.4, candidate, stop=True)
        self.assertEqual(chassis, (0, 0, 0))
        self.assertEqual(gimbal, (0, 0))
        self.assertIsNone(controller.pitch_trial)

    def test_search_explores_pitch_before_wide_yaw(self):
        controller = self.running()
        controller._begin_search(2)
        self.assertEqual(controller.waypoints[:2], [(-16, 6), (-16, 12)])
        self.assertEqual(controller.waypoints[6:8], [(-23, 0), (-9, 0)])
        self.assertTrue(all(-25 <= pitch <= -5 for pitch, _ in controller.waypoints))

    def test_recent_bend_prioritizes_image_direction_even_with_reversed_motor_sign(self):
        for side in (-1, 1):
            controller = ContinuousFollower(turn_sign=-1)
            self.tick(controller, 1, lane(), start=True, stationary=True)
            for now in (1.1, 1.2, 1.3):
                self.tick(controller, now, lane(error=side*.2, heading=side*.3,
                                                curvature=side*.2))
            controller._begin_search(2)
            self.assertEqual(controller.waypoints[:2], [(-16, side*6), (-16, side*12)])
            self.assertEqual(controller._recent_bend(2), side)

    def test_bend_hint_requires_multiple_observed_frames_and_expires(self):
        controller = self.running()
        curve = lane(error=-.3, heading=-.4, curvature=-.2)
        self.tick(controller, 1.1, curve)
        self.assertEqual(controller._recent_bend(1.2), 0)
        for now in (1.2, 1.3):
            self.tick(controller, now, curve)
        self.assertEqual(controller._recent_bend(2), -1)
        self.assertEqual(controller._recent_bend(4.4), 0)
        self.tick(controller, 1.4, curve, stop=True)
        self.assertEqual(controller._recent_bend(1.5), 0)

    def test_lateral_offset_or_inferred_lane_does_not_claim_bend(self):
        for candidate in (lane(error=-.8), lane(error=-.3, heading=-.5,
                          reason='single-edge estimate: 1/12', valid=False)):
            controller = self.running()
            for now in (1.1, 1.2, 1.3):
                self.tick(controller, now, candidate)
            self.assertEqual(controller._recent_bend(1.4), 0)

    def test_small_sweep_moves_and_acquires_before_target_without_dwell(self):
        controller = self.running()
        controller._begin_search(2, self.odometry)
        chassis, gimbal = self.tick(controller, 2.05, lane(error=None, valid=False),
                                   stationary=True)
        self.assertEqual(chassis, (0, 0, 0))
        self.assertGreaterEqual(gimbal[1], 8)
        chassis, gimbal = self.tick(controller, 2.1, lane(), stationary=True,
                                   pose=(-16, 3, -16, 3))
        self.assertEqual(controller.state, 'ALIGN_PATH')
        self.assertEqual(controller.scan_index, 0)
        self.assertEqual(gimbal, (0, 0))
        self.assertEqual(chassis, (0, 0, 0))

    def test_early_alignment_handoff_requires_fresh_centered_lane(self):
        for candidate, early in ((lane(error=.05), True),
                                 (lane(error=None, valid=False), False),
                                 (lane(error=.7), False),
                                 (lane(error=.05, reason='single-edge estimate:', valid=False), False)):
            controller = self.running()
            controller._begin_search(2, self.odometry)
            self.tick(controller, 2.1, lane(), stationary=True, pose=(-16, 12, -16, 12))
            chassis, _ = self.tick(controller, 2.2, candidate,
                                   pose=(-16, 4, -16, 12), odometry=(0, 0, 8))
            self.assertEqual(controller.state, 'FOLLOW' if early else 'ALIGN_PATH')
            self.assertEqual(chassis[0], .04 if early else 0)

    def test_search_still_stops_immediately_on_space_or_focus_loss(self):
        for kwargs in ({'stop': True}, {'focused': False}):
            controller = self.running()
            controller._begin_search(2, self.odometry)
            self.assertEqual(self.tick(controller, 2.05, None, **kwargs),
                             ((0, 0, 0), (0, 0)))
            self.assertFalse(controller.active)

    def test_async_none_return_is_accepted_only_for_connected_gimbal(self):
        gimbal = Mock()
        gimbal._client = SimpleNamespace(_running=True, _conn=SimpleNamespace(_sock=object()))
        gimbal.drive_speed.return_value = None
        self.assertIsNone(send_gimbal_speed(gimbal, 0, 5))
        gimbal._client._running = False
        with self.assertRaises(RuntimeError):
            send_gimbal_speed(gimbal, 0, 5)

    def test_three_turn_recoveries_with_one_start_in_two_gimbal_rate_models(self):
        for rate_is_ground in (True, False):
            controller = ContinuousFollower()
            x = y = body_yaw = camera_yaw = 0.
            pitch = -16.
            chassis = (0., 0., 0.)
            gimbal = (0., 0.)
            following_frames = 0
            recoveries = 0
            previous = 'STOPPED'
            dt = .05
            for index in range(1200):
                now = 1+index*dt
                body_yaw += chassis[2]*dt
                if rate_is_ground:
                    camera_yaw += gimbal[1]*dt
                else:
                    camera_yaw += (chassis[2]+gimbal[1])*dt
                pitch += gimbal[0]*dt
                x += math.cos(math.radians(body_yaw))*chassis[0]*dt
                y += math.sin(math.radians(body_yaw))*chassis[0]*dt
                relative_yaw = camera_yaw-body_yaw
                missing = lane(error=None, valid=False)
                if controller.state in ('FOLLOW', 'COAST'):
                    following_frames += 1
                    candidate = lane() if following_frames < 35 else missing
                elif controller.state == 'SEARCH':
                    candidate = lane(valid=False) if abs(relative_yaw) >= 8 else missing
                else:
                    candidate = lane()
                chassis, gimbal = controller.update(
                    now, (pitch, relative_yaw, pitch, camera_yaw),
                    (x, y, body_yaw), candidate, now, start=index == 0,
                    stationary=abs(chassis[0]) < 1e-6 and abs(chassis[2]) < 1e-6)
                if previous == 'ALIGN_PATH' and controller.state == 'FOLLOW':
                    recoveries += 1
                    following_frames = 0
                previous = controller.state
                self.assertTrue(controller.active, controller.reason)
                if recoveries == 3:
                    break
            self.assertEqual(recoveries, 3)


if __name__ == '__main__':
    unittest.main()
