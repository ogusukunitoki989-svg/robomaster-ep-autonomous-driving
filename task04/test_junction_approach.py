"""Offline checks for the straight-then-left junction maneuver."""
import unittest
from types import SimpleNamespace

from continuous_follow import ContinuousFollower
from curve_tracking import CurveTracker
from target_engage import (BaseTargetDetector, StubTargetDetector,
                           TargetDetection, TargetEngageController,
                           normalize_target_label, should_fire_target,
                           target_cn_name, target_weight)


def frame(**kwargs):
    fields = dict(junction=False, route='normal', valid=True, error=0.,
                  confidence=1., sharp_turn=False, heading=0., curvature=0.,
                  reason='candidate only', corner_hint=0, front_blocked=False)
    fields.update(kwargs)
    return SimpleNamespace(**fields)


class JunctionApproachTests(unittest.TestCase):
    def setUp(self):
        self.controller = ContinuousFollower()
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        self.pose = (-16., 0., -16., 0.)

    def tick(self, t, result, odometry=(0., 0., 0.), **kwargs):
        return self.controller.update(t, self.pose, odometry, result, t,
                                      stationary=True, **kwargs)

    def enter(self):
        for t in (1., 1.04, 1.08):
            self.tick(t, frame(junction=True, route='straight', corner_hint=-1))
        self.tick(1.1, frame(error=-.5, heading=-.5))
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')

    def test_junction_without_left_evidence_does_not_enter_special_approach(self):
        for t in (1., 1.04, 1.08):
            self.tick(t, frame(junction=True, route='straight'))
        self.tick(1.1, frame())
        self.assertNotEqual(self.controller.state, 'JUNCTION_APPROACH')

    def test_right_or_unstable_hint_does_not_enter_special_approach(self):
        for t, hint in ((1., -1), (1.04, 1), (1.08, -1)):
            self.tick(t, frame(junction=True, route='straight', corner_hint=hint))
        self.tick(1.1, frame())
        self.assertNotEqual(self.controller.state, 'JUNCTION_APPROACH')

    def test_consistent_left_tip_can_confirm_straight_junction(self):
        for i in range(5):
            self.tick(1.+i*.04, frame(junction=True, route='straight',
                                      junction_left_tip=(.30, .55+i*.01)))
        self.tick(1.21, frame())
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
        self.assertEqual(self.controller.corner_direction, -1)

    def test_right_hint_blocks_left_tip_junction_confirmation(self):
        for i in range(6):
            self.tick(1.+i*.04, frame(junction=True, route='straight', corner_hint=1,
                                      junction_left_tip=(.30, .55+i*.01)))
        self.tick(1.25, frame())
        self.assertNotEqual(self.controller.state, 'JUNCTION_APPROACH')

    def test_normal_corner_remains_available_without_junction(self):
        for t in (1., 1.1, 1.2):
            self.tick(t, frame(corner_hint=-1))
        self.tick(1.3, frame(front_blocked=True, corner_hint=-1))
        out, _ = self.tick(1.4, frame(front_blocked=True, corner_hint=-1))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_STOP')
        self.tick(1.6, frame(front_blocked=True))
        self.assertEqual(self.controller.state, 'CORNER_TURN')

    def test_left_tip_requires_confirmed_progress_then_stops_and_pivots(self):
        self.enter()
        for t, row in ((3.1, .76), (3.2, .78), (3.3, .81)):
            out, _ = self.tick(t, frame(junction_left_tip=(.30, row)),
                               odometry=(.13, 0., 0.))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_STOP')
        self.tick(3.4, frame(), odometry=(.13, 0., 0.))
        self.tick(3.6, frame(), odometry=(.13, 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_TURN')

    def test_tip_loss_or_conflict_does_not_start_turn(self):
        self.enter()
        for t, row in ((3.1, .76), (3.2, .78)):
            self.tick(t, frame(junction_left_tip=(.30, row)), odometry=(.13, 0., 0.))
        self.tick(3.3, frame(), odometry=(.13, 0., 0.))
        self.tick(3.4, frame(junction_left_tip=(.30, .82)), odometry=(.13, 0., 0.))
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
        self.tick(3.5, frame(junction_left_tip=(.30, .84), corner_hint=1),
                  odometry=(.13, 0., 0.))
        self.assertNotEqual(self.controller.state, 'CORNER_STOP')

    def test_tip_without_selected_junction_never_triggers(self):
        for t, row in ((3.1, .76), (3.2, .78), (3.3, .81)):
            self.tick(t, frame(junction_left_tip=(.30, row)), odometry=(.13, 0., 0.))
        self.assertNotEqual(self.controller.state, 'CORNER_STOP')

    def test_aligned_confirmed_sharp_curve_resumes(self):
        c = self.controller
        c.path_tracker = CurveTracker('image')
        c.state = 'ALIGN_PATH'
        c.target_body_yaw = 0.
        c.target_world_yaw, c.target_world_pitch = 0., -16.
        c.acquired = (1., .2, .2, 0.)
        result = frame(valid=False, reason='single-boundary curve: 9/13',
                       error=.2, sharp_turn=True, centers=(.62, .54, .45),
                       boundary_bend=1, boundary_bend_strength=.7)
        out, _ = self.tick(1.1, result)
        self.assertEqual(c.state, 'FOLLOW')
        self.assertGreater(out[0], 0.)

    def test_aligned_ambiguous_junction_still_stops(self):
        c = self.controller
        c.path_tracker = CurveTracker('image')
        c.state = 'ALIGN_PATH'
        c.target_body_yaw = 0.
        c.target_world_yaw, c.target_world_pitch = 0., -16.
        c.acquired = (1., .2, .2, 0.)
        result = frame(valid=False, reason='junction ambiguous', junction=True)
        out, _ = self.tick(1.1, result)
        self.assertEqual(c.state, 'BRAKE')
        self.assertEqual(out, (0., 0., 0.))

    def test_hold_heading_then_pivot_and_reacquire(self):
        self.enter()
        out, _ = self.tick(1.2, frame(error=-.5, heading=-.5))
        self.assertGreater(out[0], 0.)
        self.assertLessEqual(out[0], .08)
        self.assertEqual(out[2], 0.)
        for t in (1.3, 1.4, 1.5):
            self.tick(t, frame(corner_hint=-1))
        for t in (3.0, 3.1, 3.2):
            self.tick(t, frame(corner_hint=-1), odometry=(.13, 0., 0.))
        self.tick(3.3, frame(corner_hint=-1, front_blocked=True), odometry=(.13, 0., 0.))
        out, _ = self.tick(3.4, frame(corner_hint=-1, front_blocked=True), odometry=(.13, 0., 0.))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_STOP')
        self.tick(3.6, frame(front_blocked=True), odometry=(.13, 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_TURN')
        out, _ = self.tick(3.7, frame(), odometry=(.13, 0., 0.))
        self.assertEqual(out[0], 0.)
        self.assertLess(out[2], 0.)
        out, _ = self.tick(3.8, frame(), odometry=(.13, 0., -88.))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'BRAKE')

    def test_blocked_without_left_evidence_stops(self):
        self.enter()
        self.tick(3.2, frame(front_blocked=True, corner_hint=1), odometry=(.13, 0., 0.))
        out, _ = self.tick(3.3, frame(front_blocked=True, corner_hint=1), odometry=(.13, 0., 0.))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'BRAKE')

    def test_junction_left_evidence_survives_loss_at_end(self):
        self.enter()
        self.tick(1.2, frame())
        self.tick(3.2, frame(front_blocked=True), odometry=(.13, 0., 0.))
        out, _ = self.tick(3.3, frame(front_blocked=True), odometry=(.13, 0., 0.))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_STOP')
        self.tick(3.5, frame(front_blocked=True), odometry=(.13, 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_TURN')
        out, _ = self.tick(3.6, frame(), odometry=(.13, 0., 0.))
        self.assertLess(out[2], 0.)

    def test_conflicting_right_evidence_clears_old_left_vote(self):
        self.enter()
        self.tick(1.2, frame(corner_hint=1))
        self.assertEqual(self.controller.corner_direction, 0)
        self.tick(3.2, frame(front_blocked=True), odometry=(.13, 0., 0.))
        self.tick(3.3, frame(front_blocked=True), odometry=(.13, 0., 0.))
        self.assertEqual(self.controller.state, 'BRAKE')

    def test_early_boundary_stops_without_premature_pivot(self):
        self.enter()
        self.tick(1.2, frame(front_blocked=True), odometry=(.03, 0., 0.))
        out, _ = self.tick(1.3, frame(front_blocked=True), odometry=(.03, 0., 0.))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
        self.assertIn('EARLY', self.controller.reason)

    def test_wide_junction_continues_past_eight_seconds(self):
        self.enter()
        for i in range(1, 20):
            t = 1.1 + i*.45
            distance = i*.02
            out, _ = self.tick(t, frame(), odometry=(distance, 0., 0.))
            self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
            self.assertGreater(out[0], 0.)
        self.tick(10., frame(front_blocked=True), odometry=(.4, 0., 0.))
        out, _ = self.tick(10.1, frame(front_blocked=True), odometry=(.4, 0., 0.))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_STOP')

    def test_wide_junction_stops_at_distance_limit(self):
        self.enter()
        out, _ = self.tick(1.2, frame(), odometry=(.91, 0., 0.))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'STOPPED')

    def test_uncertain_image_does_not_drive_blind(self):
        self.enter()
        out, _ = self.tick(1.2, frame(valid=False, error=None))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
        self.tick(1.9, frame(valid=False, error=None))
        self.assertEqual(self.controller.state, 'BRAKE')

    def test_transient_dropout_resumes_in_same_approach(self):
        self.enter()
        out, _ = self.tick(1.2, frame(valid=False, error=None))
        self.assertEqual(out, (0., 0., 0.))
        out, _ = self.tick(1.3, frame())
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
        self.assertGreater(out[0], 0.)

    def test_confirmed_straight_edge_keeps_heading(self):
        self.enter()
        result = frame(valid=False, error=None, reason='boundaries ambiguous',
                       straight_boundary_confidence=.8, straight_boundary_side=-1)
        out, _ = self.tick(1.2, result)
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
        self.assertGreater(out[0], 0.)
        self.assertEqual(out[2], 0.)

    def test_first_blocked_frame_stops_while_confirming(self):
        self.enter()
        out, _ = self.tick(1.2, frame(front_blocked=True))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')

    def test_junction_right_route_is_blocked_unless_finish_right(self):
        out, _ = self.tick(1.1, frame(junction=True, route='right', error=.4, heading=.3),
                           route_policy='straight_left')
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'BRAKE')

        c_finish = ContinuousFollower()
        c_finish.active = True
        c_finish.state = 'FOLLOW'
        out_f, _ = c_finish.update(
            1.1, self.pose, (0., 0., 0.),
            frame(junction=True, route='finish_right_right', error=.4, heading=.3),
            1.1, stationary=True, route_policy='finish_right')
        self.assertEqual(c_finish.state, 'FOLLOW')
        self.assertGreater(out_f[2], 0.)

    def test_junction_search_sweeps_left_first_and_blocks_right_view(self):
        # Trigger a recent junction, then lose the lane to enter BRAKE -> SEARCH.
        self.tick(1.0, frame(junction=True, route='left', error=-.3),
                  route_policy='start_left')
        self.tick(1.1, frame(valid=False, error=None, reason='junction ambiguous'),
                  route_policy='start_left')
        self.assertEqual(self.controller.state, 'BRAKE')
        self.tick(1.2, frame(valid=False, error=None), route_policy='start_left')
        self.tick(1.4, frame(valid=False, error=None), route_policy='start_left')
        self.assertEqual(self.controller.state, 'SEARCH')
        # Phase 1 sweeps left all the way to -90 deg; phase 2 still covers right to +90 deg.
        left_phase = self.controller.waypoints[:self.controller.search_left_phase_end]
        right_phase = self.controller.waypoints[self.controller.search_left_phase_end:]
        self.assertTrue(all(yaw <= 0 for _, yaw in left_phase))
        self.assertIn(-90, [yaw for _, yaw in left_phase])
        self.assertIn(90, [yaw for _, yaw in right_phase])
        # During phase 1, a lane seen while looking right (+18 deg) must not be acquired.
        self.controller.update(1.5, (-16., 18., -16., 18.), (0., 0., 0.),
                               frame(error=0., valid=True), 1.5,
                               stationary=True, route_policy='start_left')
        self.assertEqual(self.controller.state, 'SEARCH')
        # A lane seen while looking left (-90 deg) is acquired for 90-deg alignment.
        self.controller.update(1.6, (-16., -90., -16., -90.), (0., 0., 0.),
                               frame(error=0., valid=True), 1.6,
                               stationary=True, route_policy='start_left')
        self.assertEqual(self.controller.state, 'ALIGN_PATH')
        self.assertAlmostEqual(self.controller.target_body_yaw, -90.)

    def test_front_blocked_right_angle_sweeps_both_sides_to_90_and_pivots_without_timeout(self):
        # Regular right-angle corner (no junction): reach close to front line,
        # brake, sweep both sides up to +/-90 deg, lock track at +90 deg, and pivot 90 deg.
        self.tick(1.0, frame(front_blocked=True, valid=True, error=0.))
        out, _ = self.tick(1.1, frame(front_blocked=True, valid=True, error=0.))
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'BRAKE')
        self.tick(1.2, frame(valid=False, error=None))
        self.tick(1.4, frame(valid=False, error=None))
        self.assertEqual(self.controller.state, 'SEARCH')
        yaws = [yaw for _, yaw in self.controller.waypoints]
        self.assertIn(-90, yaws)
        self.assertIn(90, yaws)
        # Lock track at +90 deg (no operating-range fault!).
        self.controller.update(1.5, (-16., 90., -16., 90.), (0., 0., 0.),
                               frame(error=0., valid=True), 1.5, stationary=True)
        self.assertEqual(self.controller.state, 'ALIGN_PATH')
        # Even after 6.5s (past old 5s timeout), a 90-deg pivot continues smoothly.
        turn_out, _ = self.controller.update(
            8.0, (-16., 25., -16., 90.), (0., 0., 65.),
            frame(valid=False, error=None), 8.0, stationary=False)
        self.assertEqual(self.controller.state, 'ALIGN_PATH')
        self.assertGreater(turn_out[2], 24.)
        # Complete the 90-deg alignment -> resume FOLLOW.
        resume_out, _ = self.controller.update(
            8.5, (-16., 0., -16., 90.), (0., 0., 90.),
            frame(error=0., valid=True), 8.5, stationary=False)
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertGreater(resume_out[0], 0.)

    def test_two_phase_search_unlocks_right_side_after_left_phase_exhausted(self):
        self.tick(1.0, frame(junction=True, route='left', error=-.2),
                  route_policy='start_left')
        self.tick(1.1, frame(valid=False, error=None), route_policy='start_left')
        self.tick(1.2, frame(valid=False, error=None), route_policy='start_left')
        self.tick(1.4, frame(valid=False, error=None), route_policy='start_left')
        self.assertEqual(self.controller.state, 'SEARCH')
        # Advance into phase 2 (right fallback after left 0..-90 found nothing).
        self.controller.scan_index = self.controller.search_left_phase_end
        self.controller.update(1.5, (-16., 85., -16., 85.), (0., 0., 0.),
                               frame(error=0., valid=True), 1.5,
                               stationary=True, route_policy='start_left')
        self.assertEqual(self.controller.state, 'ALIGN_PATH')
        self.assertAlmostEqual(self.controller.target_body_yaw, 85.)

    def test_wide_angle_straight_edge_in_search_pivots_toward_track(self):
        self.controller._begin_search(1.0, (0., 0., 0.))
        edge = frame(valid=False, error=None, reason='boundaries ambiguous',
                     straight_boundary_confidence=.82, straight_boundary_side=-1)
        self.controller.update(1.1, (-16., -85., -16., -85.), (0., 0., 0.),
                               edge, 1.1, stationary=True)
        self.assertEqual(self.controller.state, 'SEARCH')
        self.controller.update(1.2, (-16., -85., -16., -85.), (0., 0., 0.),
                               edge, 1.2, stationary=True)
        self.assertEqual(self.controller.state, 'ALIGN_PATH')
        self.assertAlmostEqual(self.controller.target_body_yaw, -85.)

    def test_normal_driving_in_start_left_before_junction_is_not_throttled(self):
        # Before any junction appears, normal driving in start_left should reach normal cruise speed
        # and still allow normal right corner detection.
        for i in range(1, 20):
            out, _ = self.tick(1.0+i*.05, frame(error=0., valid=True),
                               route_policy='start_left')
        self.assertGreater(out[0], .15)
        for t in (2.1, 2.2, 2.3):
            self.tick(t, frame(corner_hint=1), route_policy='start_left')
        self.assertEqual(self.controller.corner_direction, 1)

    def test_left_tip_blocks_right_swing_and_locks_heading_until_left_pivot(self):
        # Build up a slight right swing just before the left corner tip appears.
        self.tick(1.0, frame(error=.5, heading=.4, valid=True))
        self.assertGreater(self.controller.output[2], 0.)
        # The very first frame showing the left blue-island tip must stop any
        # rightward swing immediately even if the right branch pulls error > 0.
        out1, _ = self.tick(1.05, frame(error=.6, heading=.5, valid=True,
                                        junction_left_tip=(.26, .58)),
                            odometry=(0., 0., 0.))
        self.assertLessEqual(out1[2], 0.)
        self.assertLessEqual(out1[0], .08 + 1e-6)
        # 3 advancing tip frames lock the straight approach heading (ignoring
        # the right-branch trajectory) and then pivot left 90 deg at front_blocked.
        self.tick(1.10, frame(error=.65, heading=.55, valid=True,
                              junction_left_tip=(.26, .61)),
                  odometry=(.02, 0., 0.))
        self.tick(1.15, frame(error=.7, heading=.6, valid=True,
                              junction_left_tip=(.26, .64)),
                  odometry=(.04, 0., 0.))
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
        # Even if a strong right-branch corridor appears in front, hold straight heading!
        hold_out, _ = self.tick(1.25, frame(error=.8, heading=.7, valid=True),
                                odometry=(.09, 0., 0.))
        self.assertEqual(hold_out[2], 0.)
        self.assertGreater(hold_out[0], 0.)
        # Reaching close to the front boundary stops cleanly and pivots left 90 deg.
        self.tick(1.35, frame(front_blocked=True, valid=False, error=None),
                  odometry=(.10, 0., 0.))
        stop_out, _ = self.tick(1.40, frame(front_blocked=True, valid=False, error=None),
                                odometry=(.10, 0., 0.))
        self.assertEqual(stop_out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_STOP')
        self.tick(1.60, frame(front_blocked=True, valid=False, error=None),
                  odometry=(.10, 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_TURN')
        pivot_out, _ = self.tick(1.65, frame(valid=False, error=None),
                                 odometry=(.10, 0., 0.))
        self.assertEqual(pivot_out[0], 0.)
        self.assertLess(pivot_out[2], 0.)

    def test_finish_right_still_allows_right_turn_past_left_tip(self):
        out, _ = self.tick(1.1, frame(error=.6, heading=.5, valid=True,
                                      junction_left_tip=(.26, .60)),
                           route_policy='finish_right')
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertGreater(out[2], 0.)

    def test_tip_guard_crosses_open_intersection_straight_to_front_line_then_pivots_90(self):
        # 3 advancing left-tip frames lock the straight approach heading.
        for i, row in enumerate((.58, .62, .66)):
            self.tick(1.0+i*.05, frame(error=.4, heading=.3, valid=True,
                                       junction_left_tip=(.25, row)),
                      odometry=(i*.02, 0., 0.))
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
        # Even across the open center of the intersection where neither
        # dual edges nor the left tip are visible, keep driving straight at crawl speed.
        for i in range(1, 5):
            out, _ = self.tick(1.2+i*.1, frame(valid=False, error=None),
                               odometry=(.04+i*.04, 0., 0.))
            self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
            self.assertGreater(out[0], 0.)
            self.assertLessEqual(out[0], .07 + 1e-6)
            self.assertEqual(out[2], 0.)
        # First front_blocked frame brakes immediately; 2nd confirms CORNER_STOP -> 90-deg left pivot.
        b1, _ = self.tick(1.7, frame(front_blocked=True, valid=False, error=None),
                          odometry=(.22, 0., 0.))
        self.assertEqual(b1, (0., 0., 0.))
        b2, _ = self.tick(1.75, frame(front_blocked=True, valid=False, error=None),
                          odometry=(.22, 0., 0.))
        self.assertEqual(b2, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_STOP')
        self.tick(1.95, frame(front_blocked=True, valid=False, error=None),
                  odometry=(.22, 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_TURN')
        pivot, _ = self.tick(2.0, frame(valid=False, error=None),
                             odometry=(.22, 0., 0.))
        self.assertEqual(pivot[0], 0.)
        self.assertLess(pivot[2], 0.)
        # Finish 90-deg left turn cleanly.
        done, _ = self.tick(2.5, frame(valid=False, error=None),
                            odometry=(.22, 0., -89.))
        self.assertEqual(done, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'BRAKE')

    def test_first_front_blocked_frame_in_follow_brakes_immediately(self):
        self.tick(1.0, frame(error=0., valid=True))
        self.assertGreater(self.controller.output[0], 0.)
        out, _ = self.tick(1.05, frame(front_blocked=True, error=0., valid=True))
        self.assertEqual(out, (0., 0., 0.))

    def test_straight_open_junction_with_left_tip_never_turns_like_corner(self):
        # At a straight-priority T-junction (straight_left + forward_open=True),
        # seeing an advancing left blue-island tip must NOT trigger a 90-deg turn
        # or sharp left steering into the side branch.
        for i, row in enumerate((.58, .62, .66, .70)):
            out, _ = self.tick(
                1.0+i*.05,
                frame(error=-.8, heading=-.6, valid=True, forward_open=True,
                      junction_left_tip=(.26, row)),
                odometry=(i*.02, 0., 0.), route_policy='straight_left')
            self.assertEqual(self.controller.state, 'FOLLOW')
            self.assertGreater(out[0], 0.)
            self.assertLessEqual(abs(out[2]), 6. + 1e-6)
        # Even if the left side opening temporarily breaks the 3-row pair while
        # forward_open stays True, keep rolling straight past the opening.
        out_gap, _ = self.tick(
            1.25,
            frame(valid=False, error=None, forward_open=True,
                  junction_left_tip=(.26, .74)),
            odometry=(.10, 0., 0.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertGreater(out_gap[0], 0.)
        self.assertLessEqual(abs(out_gap[2]), 4. + 1e-6)

    def test_start_left_90_pivot_sets_completion_flag_for_route_policy(self):
        from track_drive import RoutePolicy
        policy = RoutePolicy()
        self.assertEqual(policy.mode, 'start_left')
        for i, row in enumerate((.58, .62, .66)):
            self.tick(1.0+i*.05, frame(error=.2, valid=True, forward_open=True,
                                       junction_left_tip=(.26, row)),
                      odometry=(i*.02, 0., 0.), route_policy=policy.mode)
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
        self.tick(1.25, frame(front_blocked=True, valid=False, error=None),
                  odometry=(.18, 0., 0.), route_policy=policy.mode)
        self.tick(1.30, frame(front_blocked=True, valid=False, error=None),
                  odometry=(.18, 0., 0.), route_policy=policy.mode)
        self.assertEqual(self.controller.state, 'CORNER_STOP')
        self.tick(1.50, frame(front_blocked=True, valid=False, error=None),
                  odometry=(.18, 0., 0.), route_policy=policy.mode)
        self.assertEqual(self.controller.state, 'CORNER_TURN')
        self.tick(1.80, frame(valid=False, error=None),
                  odometry=(.18, 0., -89.), route_policy=policy.mode)
        self.assertTrue(self.controller.start_left_turn_completed)
        policy.complete_start_left()
        self.assertEqual(policy.mode, 'straight_left')

    def test_left_inner_tip_clamps_early_left_turn_and_speed(self):
        # Inner corner is still ahead (y=0.62 < 0.72): clamp sharp left yaw and speed.
        for i in range(6):
            out, _ = self.tick(
                1.0+i*.05,
                frame(junction=True, route='start_left_left', error=-.8, heading=-.6,
                      junction_left_tip=(.28, .62)),
                route_policy='start_left')
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertLessEqual(out[0], .08 + 1e-6)
        self.assertGreaterEqual(out[2], -10. - 1e-6)

    def test_left_fork_with_advancing_left_tip_enters_junction_approach(self):
        for i in range(5):
            self.tick(1.0+i*.04,
                      frame(junction=True, route='start_left_left', error=-.2,
                            junction_left_tip=(.28, .55+i*.01)),
                      route_policy='start_left')
        self.tick(1.21, frame(), route_policy='start_left')
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
        self.assertEqual(self.controller.corner_direction, -1)

    def test_ambiguous_junction_flash_does_not_blind_pivot_left(self):
        # An unresolved junction flash (valid=False, error=None) near a right
        # corner must NOT refresh recent_junction_time or blind-guess a left
        # pivot when front_blocked appears; it must brake cleanly to search.
        self.tick(1.0, frame(junction=True, valid=False, error=None, route='uncertain'),
                  route_policy='straight_left')
        self.tick(1.2, frame(front_blocked=True, valid=False, error=None),
                  route_policy='straight_left')
        out, _ = self.tick(1.3, frame(front_blocked=True, valid=False, error=None),
                           route_policy='straight_left')
        self.assertEqual(out, (0., 0., 0.))
        self.assertIn(self.controller.state, ('BRAKE', 'SEARCH'))
        self.assertEqual(self.controller.corner_direction, 0)

    def test_confirmed_right_corner_creeps_to_front_line_then_pivots_right(self):
        # 3 frames of corner_hint=+1 confirm a right 90-deg corner.
        for i in range(3):
            self.tick(1.0+i*.08, frame(corner_hint=1, error=-.05),
                      odometry=(.02*i, 0., 0.), route_policy='straight_left')
        self.assertEqual(self.controller.corner_direction, 1)
        # Losing lane boundaries before reaching the front line creeps straight
        # to the front line rather than braking early.
        creep_out, _ = self.tick(1.30, frame(valid=False, error=None, front_blocked=False),
                                 odometry=(.08, 0., 0.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'COAST')
        self.assertGreater(creep_out[0], 0.)
        self.assertEqual(creep_out[2], 0.)
        # Reaching the front line stops and pivots +90 deg (right).
        self.tick(1.40, frame(valid=False, error=None, front_blocked=True),
                  odometry=(.12, 0., 0.), route_policy='straight_left')
        out, _ = self.tick(1.48, frame(valid=False, error=None, front_blocked=True),
                           odometry=(.12, 0., 0.), route_policy='straight_left')
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(self.controller.state, 'CORNER_STOP')
        self.tick(1.70, frame(valid=False, error=None, front_blocked=True),
                  odometry=(.12, 0., 0.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'CORNER_TURN')
        turn_out, _ = self.tick(1.78, frame(valid=False, error=None),
                                odometry=(.12, 0., 0.), route_policy='straight_left')
        self.assertEqual(turn_out[0], 0.)
        self.assertGreater(turn_out[2], 0.)

    def test_smooth_curve_track_does_not_enter_junction_approach(self):
        # A smooth planned curve must keep curving even if a transient tip is
        # reported, rather than switching to straight JUNCTION_APPROACH.
        for i in range(5):
            self.tick(
                1.0+i*.08,
                frame(valid=False, error=-.15, heading=-.2,
                      boundary_bend=-1, boundary_bend_strength=.7,
                      reason='single-boundary curve: 12/13 rows; crawl only',
                      junction_left_tip=(.25, .55+i*.02), forward_open=False),
                odometry=(.02*i, 0., 0.), route_policy='start_left')
        self.assertNotEqual(self.controller.state, 'JUNCTION_APPROACH')

    def test_start_left_turn_over_8s_still_completes_handoff(self):
        # Even if approaching and pivoting at the first fork takes > 8 s total,
        # completing the -90 deg turn under start_left still sets handoff flag.
        for i in range(4):
            self.tick(1.0+i*.08,
                      frame(junction_left_tip=(.25, .55+i*.02), forward_open=False),
                      odometry=(.01*i, 0., 0.), route_policy='start_left')
        self.assertEqual(self.controller.state, 'JUNCTION_APPROACH')
        # Approach takes 6.5 s before reaching the front line.
        for k in range(1, 25):
            self.tick(1.30+k*.25, frame(valid=False, error=None),
                      odometry=(.05+.01*k, 0., 0.), route_policy='start_left')
        self.tick(7.60, frame(valid=False, error=None, front_blocked=True),
                  odometry=(.30, 0., 0.), route_policy='start_left')
        self.tick(7.70, frame(valid=False, error=None, front_blocked=True),
                  odometry=(.30, 0., 0.), route_policy='start_left')
        self.assertEqual(self.controller.state, 'CORNER_STOP')
        self.tick(8.00, frame(valid=False, error=None, front_blocked=True),
                  odometry=(.30, 0., 0.), route_policy='start_left')
        self.assertEqual(self.controller.state, 'CORNER_TURN')
        # Finish turning at t=10.5 s (> 8 s after approach start).
        self.tick(10.50, frame(valid=False, error=None),
                  odometry=(.30, 0., -89.), route_policy='start_left')
        self.assertTrue(self.controller.start_left_turn_completed)

    def test_corner_turn_cooldown_prevents_back_to_back_pivots(self):
        # Confirm a right corner and complete the +90 deg pivot.
        for i in range(3):
            self.tick(1.0+i*.08, frame(corner_hint=1, error=-.05),
                      odometry=(.02*i, 0., 0.), route_policy='straight_left')
        self.tick(1.30, frame(valid=False, error=None, front_blocked=True),
                  odometry=(.10, 0., 0.), route_policy='straight_left')
        self.tick(1.38, frame(valid=False, error=None, front_blocked=True),
                  odometry=(.10, 0., 0.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'CORNER_STOP')
        self.tick(1.60, frame(valid=False, error=None, front_blocked=True),
                  odometry=(.10, 0., 0.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'CORNER_TURN')
        self.tick(2.20, frame(valid=False, error=None),
                  odometry=(.10, 0., 89.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'BRAKE')
        # Immediately seeing opposite corner_hint=-1 + front_blocked must NOT
        # trigger another CORNER_STOP pivot in place during the 3 s cooldown.
        for i in range(5):
            self.tick(2.30+i*.08,
                      frame(valid=False, error=None, corner_hint=-1, front_blocked=True),
                      odometry=(.10, 0., 89.), route_policy='straight_left')
            self.assertNotEqual(self.controller.state, 'CORNER_STOP')
            self.assertNotEqual(self.controller.state, 'CORNER_TURN')

    def test_search_sweeps_both_sides_up_to_120_degrees(self):
        self.controller._begin_search(1.0, (0., 0., 0.))
        yaws = [yaw for _, yaw in self.controller.waypoints]
        self.assertIn(-120, yaws)
        self.assertIn(120, yaws)
        # Operating range accepts +/-120 deg during search without faulting.
        self.pose = (-16., -120., -16., -120.)
        self.tick(1.2, frame(valid=False, error=None),
                  odometry=(0., 0., 0.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'SEARCH')

    def test_brake_resumes_creep_to_front_line_when_t_junction_confirmed(self):
        # Robot brakes early on lane loss, then 3 frames of corner_hint=-1
        # (from dead-end T-junction topology) resume straight creep to front line.
        self.tick(1.0, frame(valid=False, error=None, front_blocked=False),
                  odometry=(.0, 0., 0.), route_policy='start_left')
        self.tick(1.3, frame(valid=False, error=None, front_blocked=False),
                  odometry=(.0, 0., 0.), route_policy='start_left')
        self.assertEqual(self.controller.state, 'BRAKE')
        for i in range(3):
            self.tick(1.36+i*.05,
                      frame(valid=False, error=None, corner_hint=-1, front_blocked=False),
                      odometry=(.0, 0., 0.), route_policy='start_left')
        self.assertEqual(self.controller.state, 'COAST')
        self.assertEqual(self.controller.corner_direction, -1)
        out, _ = self.tick(1.56,
                           frame(valid=False, error=None, corner_hint=-1, front_blocked=False),
                           odometry=(.02, 0., 0.), route_policy='start_left')
        self.assertGreater(out[0], 0.)
        self.assertAlmostEqual(out[2], 0., delta=1e-6)

    def test_search_verify_hold_expires_and_resumes_gimbal_sweep(self):
        # A candidate whose second confirming frame never arrives must not
        # freeze the gimbal indefinitely waiting for a frame.
        self.controller._begin_search(1.0, (0., 0., 0.))
        flaky = frame(valid=False, error=.2, heading=.1, confidence=.85,
                      centers=(.5, .5, .5),
                      reason='single-boundary curve: 10/13 rows; crawl only')
        _, g1 = self.tick(1.05, flaky, odometry=(0., 0., 0.))
        self.assertEqual(g1, (0., 0.))
        # Keep ticking with the same image timestamp until > 0.35 s elapses:
        # verify hold expires and the gimbal resumes sweeping.
        _, g2 = self.controller.update(1.25, self.pose, (0., 0., 0.), flaky, 1.05,
                                       stationary=True)
        self.assertEqual(g2, (0., 0.))
        # Fresh video timestamp with non-confirming frame after timeout also sweeps:
        _, g3 = self.controller.update(1.45, self.pose, (0., 0., 0.),
                                       frame(valid=False, error=None), 1.45,
                                       stationary=True)
        self.assertNotEqual(g3[1], 0.)

    def test_straight_left_search_sweeps_left_first_by_default(self):
        # At a dead-end T-junction under straight_left with no right-turn cue,
        # SEARCH must sweep LEFT first (-30..-120) before right (+30..+120).
        self.controller.route_policy = 'straight_left'
        self.controller._begin_search(1.0, (0., 0., 0.))
        first_nonzero = next(yaw for _, yaw in self.controller.waypoints if yaw != 0)
        self.assertLess(first_nonzero, 0)
        self.assertIn(-120, [yaw for _, yaw in self.controller.waypoints])
        self.assertIn(120, [yaw for _, yaw in self.controller.waypoints])
        # Under finish_right, default sweep turns right first.
        self.controller.route_policy = 'finish_right'
        self.controller._begin_search(2.0, (0., 0., 0.))
        first_nonzero_right = next(yaw for _, yaw in self.controller.waypoints if yaw != 0)
        self.assertGreater(first_nonzero_right, 0)

    def test_finish_bay_auto_entry_steers_right_and_parks_cleanly(self):
        # Record start heading = 0 deg, simulate having driven >= 5 m and
        # returned with opposite heading ~175 deg.
        self.tick(1.0, frame(valid=True, error=0.), odometry=(0., 0., 0.),
                  route_policy='start_left')
        self.controller.total_distance_m = 13.0
        # Two consecutive dual-bay finish detections enter FINISH_APPROACH.
        fb_frame = frame(valid=False, error=None, finish_bay_seen=True,
                         finish_bay_both_outer=True, finish_bay_error=.35,
                         finish_end_wall_y=.38)
        self.tick(2.0, fb_frame, odometry=(0., 0., 176.), route_policy='straight_left')
        out, _ = self.tick(2.08, fb_frame, odometry=(.02, 0., 176.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_APPROACH')
        self.assertGreater(out[0], 0.)
        self.assertGreater(out[2], 0.)  # steers RIGHT into finish bay
        # Seeing the far end wall early (y=0.58) anchors and keeps creeping
        # forward over the "终点" text instead of stopping prematurely.
        early_wall = frame(valid=False, error=None, finish_bay_seen=False,
                           finish_bay_error=.05, finish_end_wall_y=.58)
        self.tick(3.0, early_wall, odometry=(.38, 0., 176.), route_policy='straight_left')
        creep_out, _ = self.tick(3.08, early_wall, odometry=(.40, 0., 176.),
                                 route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_APPROACH')
        self.assertGreater(creep_out[0], 0.)
        # Reaching deep end wall (y >= 0.72) parks cleanly over "终点".
        deep_wall = frame(valid=False, error=None, finish_bay_seen=False,
                          finish_bay_error=.02, finish_end_wall_y=.74)
        self.tick(4.0, deep_wall, odometry=(.60, 0., 176.), route_policy='straight_left')
        park_out, park_g = self.tick(4.08, deep_wall, odometry=(.62, 0., 176.),
                                     route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_PARKED')
        self.assertEqual(park_out, (0., 0., 0.))
        self.assertEqual(park_g, (0., 0.))

    def test_finish_bay_anchor_advances_onto_finish_text_even_if_wall_occluded(self):
        self.tick(1.0, frame(valid=True, error=0.), odometry=(0., 0., 0.),
                  route_policy='start_left')
        self.controller.total_distance_m = 13.0
        fb_frame = frame(valid=False, error=None, finish_bay_seen=True,
                         finish_bay_both_outer=True, finish_bay_error=.20)
        self.tick(2.0, fb_frame, odometry=(0., 0., 176.), route_policy='straight_left')
        self.tick(2.08, fb_frame, odometry=(.02, 0., 176.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_APPROACH')
        # Anchor when end wall crosses y >= 0.55 after >= 0.30 m travel.
        anchor_frame = frame(valid=False, error=None, finish_bay_error=.02,
                             finish_end_wall_y=.57)
        self.tick(3.0, anchor_frame, odometry=(.50, 0., 176.), route_policy='straight_left')
        self.tick(3.08, anchor_frame, odometry=(.52, 0., 176.), route_policy='straight_left')
        self.assertIsNotNone(self.controller.finish_wall_anchor_traveled)
        # Still moving before +0.38 m from anchor even if wall_y disappears.
        blank = frame(valid=False, error=None, finish_bay_error=.0, finish_end_wall_y=None)
        mid_out, _ = self.tick(4.0, blank, odometry=(.80, 0., 176.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_APPROACH')
        self.assertGreater(mid_out[0], 0.)
        # Parks cleanly once +0.38 m past anchor is reached.
        park_out, _ = self.tick(5.0, blank, odometry=(.92, 0., 176.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_PARKED')
        self.assertEqual(park_out, (0., 0., 0.))

    def test_finish_bay_ignored_early_in_lap_at_start_heading(self):
        self.tick(1.0, frame(valid=True, error=0.), odometry=(0., 0., 0.),
                  route_policy='start_left')
        fb_frame = frame(valid=True, error=0., finish_bay_seen=True,
                         finish_bay_both_outer=True, finish_bay_error=.30)
        for i in range(4):
            self.tick(1.1+i*.08, fb_frame, odometry=(.1*i, 0., 5.),
                      route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FOLLOW')

    def test_start_left_pending_stability_drives_smoothly_without_braking(self):
        pending = frame(valid=False, junction=True, route='start_left_left',
                        error=-.05, reason='junction candidate pending stability: start_left_left')
        out, _ = self.tick(1.0, pending, odometry=(0., 0., 0.), route_policy='start_left')
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertGreater(out[0], 0.)

    def test_black_line_stops_3s_resumes_and_enforces_cooldown(self):
        # Two consecutive frames seeing a black line at y>=0.60 trigger 3.0s hold.
        bl = frame(valid=True, error=0., black_line_seen=True, black_line_y=.66)
        out1, _ = self.tick(1.00, bl, odometry=(0., 0., 0.))
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertGreater(out1[0], 0.)
        out2, _ = self.tick(1.08, bl, odometry=(.02, 0., 0.))
        self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
        self.assertEqual(out2, (0., 0., 0.))
        # Remains stopped for full 3.0 seconds.
        for t in (2.0, 3.0, 3.9):
            o, _ = self.tick(t, bl, odometry=(.02, 0., 0.))
            self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
            self.assertEqual(o, (0., 0., 0.))
        # At t=4.10 (> 1.08 + 3.0), resumes FOLLOW cleanly.
        self.tick(4.10, bl, odometry=(.02, 0., 0.))
        self.assertEqual(self.controller.state, 'FOLLOW')
        # Immediately seeing the SAME black line (< 0.65 m away) must NOT re-stop.
        for k in range(4):
            o, _ = self.tick(4.20 + k*.08, bl, odometry=(.20 + k*.05, 0., 0.))
            self.assertEqual(self.controller.state, 'FOLLOW')
            self.assertGreater(o[0], 0.)
        # After clearing >= 0.65 m and >= 2.0 s, next black line triggers again.
        self.tick(6.50, bl, odometry=(.90, 0., 0.))
        o_next, _ = self.tick(6.58, bl, odometry=(.94, 0., 0.))
        self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
        self.assertEqual(o_next, (0., 0., 0.))
        self.assertEqual(self.controller.black_line_stop_count, 2)

    def test_black_line_custom_target_action_hook_and_gimbal_realign(self):
        calls = []
        def aim_and_fire(ctrl, now, pose, odometry, result):
            calls.append(now)
            if len(calls) < 2:
                return False, (10., 25.), 'AIMING TARGET'
            return True, (0., 0.), 'TARGET HIT'

        self.controller = ContinuousFollower(black_line_hold_s=3.0,
                                             black_line_action=aim_and_fire)
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        near_bl = frame(valid=True, error=0., black_line_seen=True, black_line_y=.74)
        out, g = self.tick(1.0, near_bl, odometry=(0., 0., 0.))
        self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(g, (10., 25.))
        # Simulate gimbal still panned away from forward when action completes:
        # controller must transition to ALIGN_VIEW to recenter before driving.
        out2, _ = self.controller.update(1.2, (-5., 30., -5., 30.), (0., 0., 0.),
                                         near_bl, 1.2, stationary=True)
        self.assertEqual(self.controller.state, 'ALIGN_VIEW')
        self.assertEqual(out2, (0., 0., 0.))

    def test_target_engage_stub_falls_back_to_3s_hold_and_resumes(self):
        engage = TargetEngageController(detector=StubTargetDetector(), fallback_hold_s=3.0)
        self.controller = ContinuousFollower(black_line_hold_s=3.0, black_line_action=engage)
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        near_bl = frame(valid=True, error=0., black_line_seen=True, black_line_y=.74)
        out1, _ = self.tick(1.0, near_bl, odometry=(0., 0., 0.))
        self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
        self.assertEqual(out1, (0., 0., 0.))
        self.tick(2.5, near_bl, odometry=(0., 0., 0.))
        self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
        self.tick(4.1, near_bl, odometry=(0., 0., 0.))
        self.assertEqual(self.controller.state, 'FOLLOW')

    def test_target_engage_controller_full_scan_lock_fire_realign_flow(self):
        class MockDetector(BaseTargetDetector):
            ready = True
            def __init__(self):
                self.calls = 0
            def detect(self, img):
                self.calls += 1
                if self.calls == 1:
                    return TargetDetection(found=False)
                if self.calls <= 4:
                    return TargetDetection(
                        found=True, label='tank', confidence=.95,
                        cx=.66, cy=.42, bbox=(.60, .34, .72, .50))
                return TargetDetection(
                    found=True, label='tank', confidence=.98,
                    cx=.502, cy=.501, bbox=(.44, .42, .56, .58))

        fired = []
        announced = []
        engage = TargetEngageController(
            detector=MockDetector(),
            fire_fn=lambda: fired.append('FIRE'),
            identify_frames=3,
            lock_frames=3,
            lock_hold_s=.2,
            settle_min_s=.15,
            pre_fire_settle_s=.10,
            fire_settle_s=.20,
            announce_fn=announced.append,
        )
        engage.update_frame(object())
        self.controller = ContinuousFollower(black_line_hold_s=3.0, black_line_action=engage)
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        near_bl = frame(valid=True, error=0., black_line_seen=True, black_line_y=.75)
        # 1) Enter BLACK_LINE_STOP -> SETTLE raises gimbal toward -2 deg
        out, g_raise = self.tick(1.0, near_bl, odometry=(0., 0., 0.))
        self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
        self.assertEqual(out, (0., 0., 0.))
        self.assertEqual(engage.phase, 'SETTLE')
        self.assertGreater(g_raise[0], 0.)  # raising pitch from -16 toward -2
        # 2) Once chassis stationary & gimbal raised, enter SEARCH_TARGET
        self.controller.update(1.20, (-2., 0., -2., 0.), (0., 0., 0.), near_bl, 1.20, stationary=True)
        self.assertEqual(engage.phase, 'SEARCH_TARGET')
        # 3) First scan frame sees nothing -> still scanning
        self.controller.update(1.28, (-2., -10., -2., -10.), (0., 0., 0.), near_bl, 1.28, stationary=True)
        self.assertEqual(engage.phase, 'SEARCH_TARGET')
        # 4) 3 frames identify 'tank' (weight 5) -> print announcement & switch to LOCK_TARGET
        for t in (1.36, 1.44):
            self.controller.update(t, (-2., -10., -2., -10.), (0., 0., 0.), near_bl, t, stationary=True)
            self.assertEqual(engage.phase, 'IDENTIFY')
        out, g_lock = self.controller.update(1.52, (-2., -10., -2., -10.), (0., 0., 0.), near_bl, 1.52, stationary=True)
        self.assertEqual(engage.phase, 'LOCK_TARGET')
        self.assertGreater(g_lock[1], 0.)  # target right-of-center -> steer right
        self.assertTrue(any('坦克' in msg and 'tank' in msg for msg in announced))
        # 5) 3 centered frames over >= 0.2s lock target -> FIRE -> settle -> ALIGN_VIEW
        for t in (1.60, 1.72, 1.85):
            self.controller.update(t, (-2., -10., -2., -10.), (0., 0., 0.), near_bl, t, stationary=True)
        self.assertEqual(engage.phase, 'FIRE')
        # Pre-fire settle 0.10s then single IR pulse
        self.controller.update(2.00, (-2., -10., -2., -10.), (0., 0., 0.), near_bl, 2.00, stationary=True)
        self.assertEqual(fired, ['FIRE'])
        self.assertEqual(engage.fire_count, 1)
        # Post-fire settle 0.20s -> returns done=True -> ALIGN_VIEW to realign gimbal
        self.controller.update(2.25, (-2., -10., -2., -10.), (0., 0., 0.), near_bl, 2.25, stationary=True)
        self.assertEqual(self.controller.state, 'ALIGN_VIEW')

    def test_target_engage_five_station_optimal_top3_selection_skips_tent_and_castle(self):
        # Verify real best.pt label mapping & full 5-station optimal 3-shot selection.
        self.assertEqual(normalize_target_label('castle'), 'castle')
        self.assertEqual(normalize_target_label('armored vehicle'), 'armored vehicle')
        self.assertEqual(target_weight('tent'), 1)
        self.assertEqual(target_weight('castle'), 2)
        self.assertEqual(target_weight('bridge'), 3)
        self.assertEqual(target_weight('armored vehicle'), 4)
        self.assertEqual(target_weight('tank'), 5)
        self.assertEqual(target_cn_name('castle'), '地堡')
        self.assertEqual(target_cn_name('armored vehicle'), '装甲车')

        station_order = ['tent', 'bridge', 'castle', 'armored vehicle', 'tank']
        current_label = ['tent']

        class SequenceDetector(BaseTargetDetector):
            ready = True
            def detect(self, img):
                return TargetDetection(
                    found=True, label=current_label[0], confidence=.91,
                    cx=.50, cy=.50, bbox=(.44, .42, .56, .58))

        fired_targets = []
        announced = []
        engage = TargetEngageController(
            detector=SequenceDetector(),
            fire_fn=lambda: fired_targets.append(current_label[0]),
            identify_frames=2,
            lock_frames=2,
            lock_hold_s=.10,
            settle_min_s=.05,
            pre_fire_settle_s=.05,
            fire_settle_s=.10,
            skip_hold_s=.10,
            announce_fn=announced.append,
        )
        engage.update_frame(object())
        self.controller = ContinuousFollower(black_line_hold_s=3.0, black_line_action=engage)
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        near_bl = frame(valid=True, error=0., black_line_seen=True, black_line_y=.75)

        t = 1.0
        x = 0.0
        for idx, lbl in enumerate(station_order, 1):
            current_label[0] = lbl
            self.controller.update(t, (-16., 0., -16., 0.), (x, 0., 0.), near_bl, t, stationary=True)
            self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
            # Step station until it completes and leaves BLACK_LINE_STOP
            for _ in range(30):
                t += 0.08
                self.controller.update(t, (-2., 0., -2., 0.), (x, 0., 0.), near_bl, t, stationary=True)
                if self.controller.state != 'BLACK_LINE_STOP':
                    break
            self.assertIn(self.controller.state, ('ALIGN_VIEW', 'FOLLOW'))
            # Realign back to driving pitch and advance past cooldown to next station
            self.controller._set_state('FOLLOW', t + 0.5, 'FOLLOWING')
            t += 3.0
            x += 1.2

        # All 5 targets were recognized and printed; ONLY top-3 high-weight targets were fired!
        self.assertEqual(len(engage.station_records), 5)
        self.assertEqual(fired_targets, ['bridge', 'armored vehicle', 'tank'])
        self.assertEqual(engage.fire_count, 3)
        self.assertIn('帐篷', engage.format_summary())
        self.assertIn('地堡', engage.format_summary())
        self.assertIn('坦克', engage.format_summary())

    def test_black_line_scans_only_outbound_five_stops_and_skips_return_leg(self):
        near_bl = frame(valid=True, error=0., black_line_seen=True, black_line_y=.74)
        t = 1.0
        x = 0.0
        for idx in range(5):
            self.assertTrue(self.controller.black_line_scan_enabled)
            out, _ = self.tick(t, near_bl, odometry=(x, 0., 0.))
            self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
            self.assertEqual(out, (0., 0., 0.))
            # Finish the 3s hold and advance 1.2 m to next outbound station.
            t += 3.1
            self.tick(t, near_bl, odometry=(x, 0., 0.))
            self.assertEqual(self.controller.state, 'FOLLOW')
            t += 2.5
            x += 1.2
        self.assertEqual(self.controller.black_line_stop_count, 5)
        self.assertFalse(self.controller.black_line_scan_enabled)
        # 6th encounter (return leg over shared entry lane) must be ignored!
        out6, _ = self.tick(t, near_bl, odometry=(x, 0., 180.))
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertGreater(out6[0], 0.)
        self.assertEqual(self.controller.black_line_stop_count, 5)

    def test_black_line_disabled_on_return_leg_beyond_distance_guard(self):
        # Even if fewer than 5 stops occurred outbound, passing 11.0 m disables
        # black-line scanning so the shared return lane never false-stops.
        self.controller.total_distance_m = 11.5
        self.assertFalse(self.controller.black_line_scan_enabled)
        near_bl = frame(valid=True, error=0., black_line_seen=True, black_line_y=.75)
        out, _ = self.tick(1.0, near_bl, odometry=(11.5, 0., 180.))
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertGreater(out[0], 0.)

    def test_should_fire_target_picks_top_three_weights_for_any_order(self):
        for order in (
            ['tent', 'bunker', 'bridge', 'armored_car', 'tank'],
            ['tank', 'armored_car', 'bridge', 'bunker', 'tent'],
            ['bunker', 'tank', 'tent', 'bridge', 'armored_car'],
        ):
            chosen = []
            for stop_idx, label in enumerate(order, 1):
                if should_fire_target(label, stop_idx, 5, len(chosen), 3):
                    chosen.append(label)
            self.assertEqual(set(chosen), {'bridge', 'armored_car', 'tank'})

    def test_finish_bay_mid_lap_glimpse_ignored_but_sustained_dual_bay_captures_even_after_restart(self):
        # Mid-lap (~5 m, reversed heading): 2 transient frames must NOT trigger
        # early FINISH_APPROACH (full-lap arming requires >= 11.5 m).
        self.tick(1.0, frame(valid=True, error=0.), odometry=(0., 0., 0.),
                  route_policy='start_left')
        self.controller.total_distance_m = 5.5
        fb_frame = frame(valid=True, error=0., finish_bay_seen=True,
                         finish_bay_both_outer=True, finish_bay_error=.35)
        self.tick(2.0, fb_frame, odometry=(5.5, 0., 175.), route_policy='straight_left')
        self.tick(2.08, fb_frame, odometry=(5.52, 0., 175.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FOLLOW')
        # Even if start_yaw was polluted by a mid-lap pause/restart (heading not
        # reversed relative to start_yaw), 4 consecutive high-purity dual-bay
        # frames after >= 2.0 m still capture FINISH_APPROACH and steer right!
        self.controller.start_yaw = -90.0
        self.controller.total_distance_m = 3.0
        self.controller.finish_bay_hits = 0
        out = None
        for k in range(4):
            out, _ = self.tick(3.0 + k*.08, fb_frame, odometry=(3.0 + k*.02, 0., 165.),
                               route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_APPROACH')
        self.assertGreater(out[2], 0.)

    def test_post_corner_turn_clears_black_line_cooldown_and_caps_launch_speed(self):
        # Stop at black line #4 right before a 90-deg corner.
        bl4 = frame(valid=True, error=0., black_line_seen=True, black_line_y=.72)
        self.tick(1.0, bl4, odometry=(0., 0., 0.))
        self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
        self.tick(4.1, bl4, odometry=(0., 0., 0.))
        self.assertEqual(self.controller.state, 'FOLLOW')
        # Perform a 90-deg left pivot just 0.50 m further (< 0.70 m normal cooldown!).
        self.controller.corner_direction = -1
        self.controller.corner_origin = (.50, 0., 0.)
        self.controller.corner_target_yaw = -90.
        self.controller._set_state('CORNER_TURN', 5.0, 'TURNING')
        self.tick(6.0, frame(valid=False, error=None), odometry=(.50, 0., -89.))
        self.assertIsNone(self.controller.last_black_line_done)
        # Resume FOLLOW right after turn: launch speed is gently capped <= 0.28 m/s
        # so the close post-corner black line #5 is not overshot.
        self.controller._set_state('FOLLOW', 6.2, 'FOLLOWING')
        out_cruise, _ = self.tick(6.3, frame(valid=True, error=0.), odometry=(.52, -.05, -90.))
        self.assertLessEqual(out_cruise[0], .28 + 1e-6)
        # Post-corner black line #5 at y=0.56 (2 frames) triggers immediately even
        # though euclidean distance from #4 is only ~0.55 m!
        bl5 = frame(valid=True, error=0., black_line_seen=True, black_line_y=.56)
        self.tick(6.4, bl5, odometry=(.52, -.15, -90.))
        out_stop, _ = self.tick(6.48, bl5, odometry=(.52, -.20, -90.))
        self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
        self.assertEqual(out_stop, (0., 0., 0.))
        self.assertEqual(self.controller.black_line_stop_count, 2)

    def test_initial_launch_speed_is_gently_capped_then_releases_to_cruise(self):
        self.controller = ContinuousFollower(speed=.60)
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        # 0.0 -> 0.8 m: soft accel and capped <= 0.20 m/s
        for i in range(1, 25):
            out, _ = self.tick(1.0 + i*.05, frame(valid=True, error=0.),
                               odometry=(.01*i, 0., 0.), route_policy='start_left')
        self.assertLessEqual(out[0], .20 + 1e-6)
        self.assertGreaterEqual(out[0], .18)
        # 0.8 -> 1.6 m: smoothly ramps cap up to <= 0.28 m/s
        self.controller.total_distance_m = 1.20
        for i in range(1, 15):
            out_mid, _ = self.tick(3.0 + i*.05, frame(valid=True, error=0.),
                                   odometry=(1.20, 0., 0.), route_policy='start_left')
        self.assertLessEqual(out_mid[0], .25)
        self.assertGreater(out_mid[0], .20)
        # Beyond 1.6 m (main track): releases smoothly to full 0.60 m/s cruise
        self.controller.total_distance_m = 2.00
        for i in range(1, 25):
            out_full, _ = self.tick(5.0 + i*.05, frame(valid=True, error=0.),
                                    odometry=(2.00, 0., 0.), route_policy='straight_left')
        self.assertGreater(out_full[0], .55)

    def test_finish_align_squares_skewed_nose_in_place_before_parking(self):
        # Simulate start_yaw = 166.7 deg (so ideal parallel finish heading = -13.3 deg),
        # returning skewed right at +0.7 deg (+14 deg right skew) with visual
        # horizontal end-wall slope = -0.13 (left-low / right-high).
        self.tick(1.0, frame(valid=True, error=0.), odometry=(0., 0., 166.7),
                  route_policy='start_left')
        self.controller.total_distance_m = 14.0
        fb_enter = frame(valid=False, error=None, finish_bay_seen=True,
                         finish_bay_both_outer=True, finish_bay_error=.20)
        self.tick(2.0, fb_enter, odometry=(0., 0., -7.0), route_policy='straight_left')
        self.tick(2.08, fb_enter, odometry=(.02, 0., -7.0), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_APPROACH')
        # Reach deep end wall while nose is skewed right (wall_slope = -0.13)
        skewed_end = frame(valid=False, error=None, finish_bay_error=0.,
                           finish_end_wall_y=.74, finish_end_wall_slope=-.13)
        self.tick(3.0, skewed_end, odometry=(.50, 0., 0.7), route_policy='straight_left')
        out_align, _ = self.tick(3.08, skewed_end, odometry=(.52, 0., 0.7),
                                 route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_ALIGN')
        self.assertEqual(out_align[0], 0.)  # zero forward motion
        # Step FINISH_ALIGN: must rotate LEFT (negative yaw) with zero forward speed
        out_rot, _ = self.tick(3.16, skewed_end, odometry=(.52, 0., 0.7),
                               route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_ALIGN')
        self.assertEqual(out_rot[0], 0.)
        self.assertLess(out_rot[2], -5.)
        # Once end-wall is level (|slope| <= 0.038) for 2 frames -> FINISH_PARKED!
        level_end = frame(valid=False, error=None, finish_bay_error=0.,
                          finish_end_wall_y=.74, finish_end_wall_slope=-.015)
        self.tick(3.30, level_end, odometry=(.52, 0., -13.0), route_policy='straight_left')
        out_park, _ = self.tick(3.38, level_end, odometry=(.52, 0., -13.0),
                                route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_PARKED')
        self.assertEqual(out_park, (0., 0., 0.))

    def test_finish_approach_steers_cleanly_without_lateral_strafe_or_heading_fight(self):
        # Pure differential (vy == 0) finish guidance: when offset left of the
        # FINISH bay center (fb_err = +0.28), chassis steers decisively right
        # without lateral strafe sliding and without competing heading lock;
        # FINISH_ALIGN squares heading strictly in place (vx == 0, vy == 0).
        self.tick(1.0, frame(valid=True, error=0.), odometry=(0., 0., 0.),
                  route_policy='start_left')
        self.controller.total_distance_m = 14.0
        fb_left = frame(valid=False, error=None, finish_bay_seen=True,
                        finish_bay_both_outer=True, finish_bay_error=.28,
                        finish_bay_heading=-.50,  # noisy heading must NOT cancel right centering!
                        finish_end_wall_y=.48, finish_end_wall_slope=.01)
        self.tick(2.0, fb_left, odometry=(0., 0., 179.), route_policy='straight_left')
        out = None
        for k in range(5):
            out, _ = self.tick(2.08 + k*.08, fb_left, odometry=(.02 + k*.01, 0., 179.),
                               route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_APPROACH')
        self.assertEqual(out[1], 0.0)        # strictly zero lateral strafe
        self.assertGreater(out[2], 6.0)      # decisive rightward centering despite noisy heading
        # Reach deep wall slightly skewed -> FINISH_ALIGN rotates in place with vy == 0
        wall_skew = frame(valid=False, error=None, finish_bay_error=.04,
                          finish_end_wall_y=.72, finish_end_wall_slope=-.10)
        self.tick(3.0, wall_skew, odometry=(.50, 0., 174.), route_policy='straight_left')
        self.tick(3.08, wall_skew, odometry=(.51, 0., 174.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_ALIGN')
        out_align, _ = self.tick(3.16, wall_skew, odometry=(.51, 0., 174.), route_policy='straight_left')
        self.assertEqual(out_align[0], 0.0)
        self.assertEqual(out_align[1], 0.0)
        self.assertLess(out_align[2], -5.0)
        # Once end-wall is level for 2 frames -> FINISH_PARKED
        centered = frame(valid=False, error=None, finish_bay_error=.02,
                         finish_end_wall_y=.72, finish_end_wall_slope=.01)
        self.tick(3.30, centered, odometry=(.51, 0., 180.), route_policy='straight_left')
        out_park, _ = self.tick(3.38, centered, odometry=(.51, 0., 180.), route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_PARKED')
        self.assertEqual(out_park, (0., 0., 0.))

    def test_target_engage_spatial_lock_ignores_second_distant_target_board(self):
        # Two boards visible simultaneously: primary armored vehicle on right (cx=0.70, large)
        # and a distant distracting board on far left (cx=0.10, smaller). Even if the primary
        # board drops out for 1 frame, gimbal must NEVER jump left toward the distant board.
        primary = TargetDetection(
            found=True, label='armored vehicle', confidence=.91,
            cx=.70, cy=.48, bbox=(.63, .38, .77, .58))
        distant = TargetDetection(
            found=True, label='armored vehicle', confidence=.88,
            cx=.10, cy=.50, bbox=(.06, .44, .14, .56))

        class DualBoardDetector(BaseTargetDetector):
            ready = True
            def __init__(self):
                self.n = 0
            def detect(self, img):
                self.n += 1
                if self.n == 5:
                    # Primary momentarily occluded; only distant left board visible!
                    return TargetDetection(
                        found=True, label=distant.label, confidence=distant.confidence,
                        cx=distant.cx, cy=distant.cy, bbox=distant.bbox,
                        candidates=(distant,))
                return TargetDetection(
                    found=True, label=primary.label, confidence=primary.confidence,
                    cx=primary.cx, cy=primary.cy, bbox=primary.bbox,
                    candidates=(primary, distant))

        engage = TargetEngageController(
            detector=DualBoardDetector(),
            identify_frames=3,
            settle_min_s=.05,
            announce_fn=lambda _: None,
        )
        engage.update_frame(object())
        self.controller = ContinuousFollower(black_line_hold_s=3.0, black_line_action=engage)
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        near_bl = frame(valid=True, error=0., black_line_seen=True, black_line_y=.75)
        self.controller.update(1.0, (-16., 0., -16., 0.), (0., 0., 0.), near_bl, 1.0, stationary=True)
        self.controller.update(1.1, (-2., 0., -2., 0.), (0., 0., 0.), near_bl, 1.1, stationary=True)
        # 3 frames identify primary right board -> LOCK_TARGET steering RIGHT (+yaw)
        for t in (1.18, 1.26, 1.34):
            _, g = self.controller.update(t, (-2., 0., -2., 0.), (0., 0., 0.), near_bl, t, stationary=True)
        self.assertEqual(engage.phase, 'LOCK_TARGET')
        # Frame 4 (both visible): steers right toward primary (+yaw > 0)
        _, g4 = self.controller.update(1.42, (-2., 0., -2., 0.), (0., 0., 0.), near_bl, 1.42, stationary=True)
        self.assertGreater(g4[1], 0.0)
        # Frame 5 (only distant left board visible): spatial lock REJECTS distant board -> holds 0!
        _, g5 = self.controller.update(1.50, (-2., 0., -2., 0.), (0., 0., 0.), near_bl, 1.50, stationary=True)
        self.assertEqual(g5, (0.0, 0.0))
        self.assertFalse(engage.latest_detection.found)
        # Frame 6 (primary reappears): immediately resumes steering RIGHT toward primary!
        _, g6 = self.controller.update(1.58, (-2., 0., -2., 0.), (0., 0., 0.), near_bl, 1.58, stationary=True)
        self.assertGreater(g6[1], 0.0)
        self.assertAlmostEqual(engage.latest_detection.cx, 0.70, places=2)

    def test_target_engage_timeout_never_misreports_fired_in_summary(self):
        # If target is confirmed for firing (weight >= 3) but never finishes locking
        # before timeout, summary must report TIMEOUT (NOT fired) and fire_count == 0.
        class OffCenterDetector(BaseTargetDetector):
            ready = True
            def detect(self, img):
                return TargetDetection(
                    found=True, label='armored vehicle', confidence=.90,
                    cx=.85, cy=.50, bbox=(.78, .40, .92, .60))

        fired = []
        engage = TargetEngageController(
            detector=OffCenterDetector(),
            fire_fn=lambda: fired.append('FIRE'),
            identify_frames=2,
            settle_min_s=.05,
            timeout_s=2.0,
            announce_fn=lambda _: None,
        )
        engage.update_frame(object())
        self.controller = ContinuousFollower(black_line_hold_s=3.0, black_line_action=engage)
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        near_bl = frame(valid=True, error=0., black_line_seen=True, black_line_y=.75)
        self.controller.update(1.0, (-16., 0., -16., 0.), (0., 0., 0.), near_bl, 1.0, stationary=True)
        for t in (1.1, 1.2, 1.3, 1.4, 3.2):
            self.controller.update(t, (-2., 0., -2., 0.), (0., 0., 0.), near_bl, t, stationary=True)
        self.assertEqual(fired, [])
        self.assertEqual(engage.fire_count, 0)
        self.assertEqual(len(engage.station_records), 1)
        self.assertFalse(engage.station_records[0]['fired'])
        self.assertEqual(engage.station_records[0]['status'], 'TIMEOUT')
        summary = engage.format_summary()
        self.assertIn('锁定超时(未射击)', summary)
        self.assertNotIn('已红外射击', summary)

    def test_finish_bay_inner_corner_guard_caps_right_cut_and_keeps_vy_zero(self):
        # Before the wide bay end wall is visible, if the right-front corner
        # already sees the angled inner-right blue/yellow border, rightward turn
        # rate is softly capped (<= 6 deg/s) and lateral strafe stays strictly 0.
        self.tick(1.0, frame(valid=True, error=0.), odometry=(0., 0., 0.),
                  route_policy='start_left')
        self.controller.total_distance_m = 14.0
        inner_corner = frame(valid=False, error=None, finish_bay_seen=True,
                             finish_bay_both_outer=True, finish_bay_error=.40,
                             finish_bay_left_blocked=False,
                             finish_bay_right_blocked=True,
                             finish_end_wall_y=None)
        self.tick(2.00, inner_corner, odometry=(.0, 0., 178.), route_policy='straight_left')
        out = None
        for k in range(5):
            out, _ = self.tick(2.08 + k*.08, inner_corner, odometry=(.02*k, 0., 178.),
                               route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FINISH_APPROACH')
        self.assertEqual(out[1], 0.0)
        self.assertLessEqual(out[2], 6.0 + 1e-6)
        self.assertGreater(out[2], 0.0)

    def test_dead_end_right_corner_not_blocked_by_single_boundary_reason_or_junction_flash(self):
        # At a 90-deg right corner with forward_open=False, 'single-boundary curve:'
        # must NOT suppress corner_hint=+1, and a single right-only junction flash
        # must NOT set left_priority or clear corner_direction=+1.
        corner_f = frame(valid=False, error=.15, forward_open=False, corner_hint=1,
                         boundary_bend=1, reason='single-boundary curve: 10/13 rows; crawl only')
        self.tick(1.00, corner_f, odometry=(0., 0., -95.))
        self.tick(1.08, corner_f, odometry=(.01, 0., -95.))
        self.assertEqual(self.controller.corner_direction, 1)
        junc_flash = frame(valid=False, error=.25, junction=True, route='straight',
                           forward_open=False, corner_hint=1, junction_left_tip=None,
                           reason='single-boundary curve: 8/13 rows; crawl only')
        self.tick(1.16, junc_flash, odometry=(.02, 0., -95.))
        self.assertEqual(self.controller.corner_direction, 1)
        self.assertFalse(self.controller._left_junction_priority(1.16))

    def test_search_ignores_front_blocked_single_boundary_and_straight_edge_no_stuck_loop(self):
        # Reproduce 185432 r4224..r4508 stuck loop: while facing a blue mat
        # (front_blocked=True), a curved yellow edge may still trigger
        # single-boundary curve or straight_boundary_confidence >= 0.72.
        # SEARCH must reject both and sweep away to an unobstructed direction.
        self.controller = ContinuousFollower(speed=.30, path_tracker=CurveTracker('image'))
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        blocked_curve = frame(
            valid=False, error=-.82, sharp_turn=True, confidence=.88,
            reason='single-boundary curve: 13/13 rows; crawl only',
            centers=(.15, .10, .07), heading=.18, curvature=.05,
            boundary_bend=1, boundary_bend_strength=.82,
            front_blocked=True, forward_open=False,
        )
        blocked_straight = frame(
            valid=False, error=None, sharp_turn=False, confidence=0.,
            reason='boundaries ambiguous (0/3 rows)',
            straight_boundary_confidence=.86, straight_boundary_side=-1,
            front_blocked=True, forward_open=False,
        )
        # Two front-blocked frames move FOLLOW -> BRAKE -> SEARCH
        self.controller.update(1.00, (-16., 1.5, -16., 1.5), (0., 0., 80.), blocked_curve, 1.00, stationary=True)
        self.controller.update(1.08, (-16., 1.5, -16., 1.5), (0., 0., 80.), blocked_curve, 1.08, stationary=True)
        self.assertEqual(self.controller.state, 'BRAKE')
        self.controller.update(1.20, (-16., 1.5, -16., 1.5), (0., 0., 80.), blocked_curve, 1.20, stationary=True)
        self.controller.update(1.30, (-16., 1.5, -16., 1.5), (0., 0., 80.), blocked_curve, 1.30, stationary=True)
        self.assertEqual(self.controller.state, 'SEARCH')
        # Repeated front-blocked single-boundary curve & straight-edge frames at
        # forward yaw must stay in SEARCH and sweep the gimbal (never loop back).
        for idx in range(4):
            f_in = blocked_curve if idx < 2 else blocked_straight
            t_k = 1.40 + idx*.08
            _, gimbal = self.controller.update(t_k, (-16., 1.5, -16., 1.5), (0., 0., 80.), f_in, t_k, stationary=True)
            self.assertEqual(self.controller.state, 'SEARCH')
            self.assertNotEqual(gimbal[1], 0.)
        # Once the sweep turns to an open view (-35 deg, front_blocked=False),
        # SEARCH reacquires cleanly and enters ALIGN_PATH.
        open_curve = frame(
            valid=False, error=-.15, sharp_turn=True, confidence=.86,
            reason='single-boundary curve: 11/13 rows; crawl only',
            centers=(.35, .42, .48), heading=-.26, curvature=-.04,
            boundary_bend=-1, boundary_bend_strength=.78,
            front_blocked=False, forward_open=False,
        )
        self.controller.update(1.80, (-16., -35., -16., -35.), (0., 0., 80.), open_curve, 1.80, stationary=True)
        self.controller.update(1.88, (-16., -35., -16., -35.), (0., 0., 80.), open_curve, 1.88, stationary=True)
        self.assertEqual(self.controller.state, 'ALIGN_PATH')

    def test_strong_smooth_curve_clears_corner_votes_and_never_false_creeps(self):
        # On a smooth continuous arc (outer blue border ahead -> forward_open=False),
        # strong boundary bend (>= 0.55) must suppress and clear corner_direction
        # so the car never aborts turning to creep straight into the outer blue mat.
        self.controller = ContinuousFollower(speed=.30, path_tracker=CurveTracker('image'))
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        # Even if a weak prior hint appeared before entering the arc:
        self.controller.corner_direction = -1
        self.controller.corner_last_seen = 1.0
        arc_frame = frame(
            valid=False, error=-.22, sharp_turn=True, confidence=.88,
            reason='single-boundary curve: 12/13 rows; crawl only',
            centers=(.26, .39, .50), heading=-.48, curvature=-.06,
            boundary_bend=-1, boundary_bend_strength=.90,
            corner_hint=-1, front_blocked=False, forward_open=False,
        )
        self.tick(1.08, arc_frame, odometry=(.02, 0., -130.))
        self.tick(1.16, arc_frame, odometry=(.04, 0., -135.))
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertEqual(self.controller.corner_direction, 0)
        self.assertEqual(len(self.controller.corner_votes), 0)

    def test_opposite_turn_continuation_cancelled_at_confirmed_corner_no_left_swing(self):
        # Reproduce 185142 r2217..r2262: after exiting a left bend (negative turn
        # command history) into a confirmed RIGHT 90-deg corner, losing edges must
        # cancel the opposite-direction left continuation and creep straight to
        # the front line instead of swinging left into the blue mat.
        self.controller = ContinuousFollower(speed=.30, path_tracker=CurveTracker('image'))
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        # Seed recent left-bend steering history as seen when exiting a left bend.
        for t in (1.00, 1.06, 1.12):
            self.controller.turn_command_history.append((t, -18.0))
        self.controller.last_steer = -18.0
        # Confirm RIGHT dead-end corner on two straight-approach frames.
        corner_hint_f = frame(
            valid=False, error=None, confidence=0.,
            reason='boundaries ambiguous (0/3 rows)',
            corner_hint=1, front_blocked=False, forward_open=False,
        )
        out1, _ = self.tick(1.18, corner_hint_f, odometry=(0., 0., -5.))
        self.assertNotIn('CONFIRMED TURN CONTINUATION', self.controller.reason)
        out2, _ = self.tick(1.24, corner_hint_f, odometry=(.01, 0., -5.))
        self.assertEqual(self.controller.corner_direction, 1)
        self.assertEqual(self.controller.state, 'COAST')
        self.assertIn('CORNER CONFIRMED - CREEPING TO FRONT LINE (RIGHT)', self.controller.reason)
        self.assertAlmostEqual(out2[2], 0.0, delta=1.0)

    def test_lane_width_preserved_across_small_pitch_jitter(self):
        from lane_follow_vision import LaneDetector
        det = LaneDetector()
        det.set_view((-16.0, 0.0, -16.0, 0.0))
        det._lane_widths = [640.0, 780.0, 920.0]
        # Normal cruise pitch jitter (2.5 deg, e.g. braking/cornering) preserves widths.
        det.set_view((-18.5, 2.0, -18.5, 2.0), yaw_tolerance=8.0, pitch_tolerance=1.2)
        self.assertEqual(det._lane_widths, [640.0, 780.0, 920.0])
        # Genuine large pitch shift (> 4 deg) still invalidates widths.
        det.set_view((-23.5, 2.0, -23.5, 2.0), yaw_tolerance=8.0, pitch_tolerance=1.2)
        self.assertIsNone(det._lane_widths)

    def test_start_box_guard_blocks_early_false_black_line_and_keeps_launch_speed_cap(self):
        # Reproduce 132116 r68 / 131715 r197: within the first 0.65 m under start_left,
        # even a spurious high-y black_line_seen must NOT trigger BLACK_LINE_STOP or
        # consume station #1 (which previously disabled the launch speed cap).
        self.controller = ContinuousFollower(speed=.60, black_line_hold_s=3.0)
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        fake_start_text_bl = frame(valid=True, error=0., black_line_seen=True, black_line_y=.89)
        self.tick(1.00, fake_start_text_bl, odometry=(0.00, 0., 0.), route_policy='start_left')
        out_early, _ = self.tick(1.08, fake_start_text_bl, odometry=(0.05, 0., 0.),
                                 route_policy='start_left')
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertEqual(self.controller.black_line_stop_count, 0)
        self.assertGreater(out_early[0], 0.)
        # Still inside start S-bend (~0.35 m): gentle launch speed cap <= 0.20 m/s stays active.
        for i in range(1, 20):
            out_mid, _ = self.tick(1.10 + i * .05, frame(valid=True, error=0.),
                                   odometry=(0.05 + 0.015 * i, 0., 0.),
                                   route_policy='start_left')
        self.assertLessEqual(out_mid[0], .20 + 1e-6)
        # Reaching real station #1 (~1.60 m): triggers BLACK_LINE_STOP #1 cleanly.
        self.controller.total_distance_m = 1.60
        real_bl1 = frame(valid=True, error=0., black_line_seen=True, black_line_y=.72)
        out_stop, _ = self.tick(2.50, real_bl1, odometry=(1.60, 0., 0.),
                                route_policy='start_left')
        self.assertEqual(self.controller.state, 'BLACK_LINE_STOP')
        self.assertEqual(out_stop, (0., 0., 0.))
        self.assertEqual(self.controller.black_line_stop_count, 1)

    def test_start_left_auto_exits_to_straight_left_after_leaving_start_segment(self):
        # Even if smooth start S-bend exit never triggers junction=True or a left
        # CORNER_TURN, leaving the start segment (>= 2.0 m or station #1) automatically
        # transitions start_left -> straight_left so later T-junctions pass straight.
        self.controller = ContinuousFollower(speed=.60, path_tracker=CurveTracker('image'))
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        self.controller.total_distance_m = 2.05
        self.tick(1.00, frame(valid=True, error=0., centers=(.5, .5, .5),
                              overlay=SimpleNamespace(shape=(360, 640, 3))),
                  odometry=(2.05, 0., 0.), route_policy='start_left')
        self.assertTrue(self.controller.start_left_turn_completed)
        self.assertEqual(self.controller.route_policy, 'straight_left')
        self.assertEqual(self.controller.state, 'FOLLOW')
        # Now facing a left side-branch with open straight corridor ahead (3rd corner exit):
        # straight_junction_pass caps steering <= 6 deg/s instead of swinging left into fork!
        t_junc = frame(
            valid=False, error=-.33, confidence=.82, sharp_turn=False,
            reason='single-boundary curve: 7/13 rows; crawl only',
            centers=(.34, .34, .34), heading=-.10, curvature=-.05,
            forward_open=True, junction_left_tip=(.13, .67),
        )
        out_pass, _ = self.tick(1.08, t_junc, odometry=(2.07, 0., 0.))
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertIn('PASSING STRAIGHT JUNCTION', self.controller.reason)
        self.assertLessEqual(abs(out_pass[2]), 6.0 + 1e-6)
        # Right after the left tip leaves the left edge of the frame (0.16 s later,
        # forward_open still True), brief hysteresis keeps straight pass active.
        t_after = frame(
            valid=False, error=-.34, confidence=.82, sharp_turn=False,
            reason='single-boundary curve: 7/13 rows; crawl only',
            centers=(.33, .33, .33), heading=-.10, curvature=-.05,
            forward_open=True, junction_left_tip=None,
        )
        out_after, _ = self.tick(1.24, t_after, odometry=(2.10, 0., 0.))
        self.assertLessEqual(abs(out_after[2]), 6.0 + 1e-6)

    def test_post_corner_cooldown_blocks_confirmed_turn_continuation_blind_swing(self):
        # Reproduce 132116 r2615..r2638: right after completing a 90-deg right CORNER_TURN
        # (traveled < 0.20 m, < 3.0 s), transient 3-frame leftward steering history must NOT
        # trigger CONFIRMED TURN CONTINUATION blind swing when edges briefly drop out.
        self.controller = ContinuousFollower(speed=.60, path_tracker=CurveTracker('image'))
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        self.controller.last_corner_turn_done = 1.00
        self.controller.last_corner_turn_origin = (0., 0., 0.)
        for t in (1.50, 1.56, 1.62):
            self.controller.turn_command_history.append((t, -30.0))
        self.controller.last_steer = -30.0
        lost = frame(valid=False, error=None, confidence=0.,
                     reason='boundaries ambiguous (2/3 rows)', forward_open=True)
        out, _ = self.tick(1.70, lost, odometry=(0.04, 0., 0.))
        self.assertNotIn('CONFIRMED TURN CONTINUATION', self.controller.reason)
        self.assertEqual(self.controller.state, 'BRAKE')
        self.assertEqual(out, (0., 0., 0.))

    def test_start_launch_guard_survives_early_route_policy_switch_and_not_found_refunds_slot(self):
        # Reproduce 111818 r49 -> r66: even if RoutePolicy switched early to
        # straight_left at d=0.07 m, within 0.85 m of launch the start-box guard
        # still blocks false black-line stops and preserves the gentle launch cap.
        self.controller = ContinuousFollower(speed=.60, black_line_hold_s=3.0)
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        self.tick(1.00, frame(valid=True, error=0.), odometry=(0.00, 0., 0.),
                  route_policy='start_left')
        fake_bl = frame(valid=True, error=0., black_line_seen=True, black_line_y=.80)
        for i in range(1, 10):
            out, _ = self.tick(1.00 + i * .05, fake_bl,
                               odometry=(0.04 * i, 0., 0.),
                               route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertEqual(self.controller.black_line_stop_count, 0)
        self.assertLessEqual(out[0], .20 + 1e-6)

        # If a later black-line stop somehow yields NOT_FOUND, refund the stop
        # slot and pop the empty record so all 5 real target stations still scan.
        class EmptyDetector(BaseTargetDetector):
            ready = True
            def detect(self, img):
                return TargetDetection(found=False)

        engage = TargetEngageController(
            detector=EmptyDetector(),
            scan_waypoints=((-2.0, 0.0),),
            settle_min_s=0.02,
            settle_max_s=0.05,
            announce_fn=lambda _: None,
        )
        engage.update_frame(object())
        c2 = ContinuousFollower(speed=.60, black_line_hold_s=3.0, black_line_action=engage)
        c2.active = True
        c2.state = 'FOLLOW'
        c2.total_distance_m = 1.60
        c2.update(1.00, (-16., 0., -16., 0.), (1.60, 0., 0.), fake_bl, 1.00, stationary=True)
        self.assertEqual(c2.state, 'BLACK_LINE_STOP')
        self.assertEqual(c2.black_line_stop_count, 1)
        for k in range(1, 30):
            t_k = 1.00 + k * 0.08
            c2.update(t_k, (-2., 0., -2., 0.), (1.60, 0., 0.), fake_bl, t_k, stationary=True)
            if c2.state != 'BLACK_LINE_STOP':
                break
        self.assertNotEqual(c2.state, 'BLACK_LINE_STOP')
        self.assertEqual(c2.black_line_stop_count, 0)
        self.assertEqual(len(engage.station_records), 0)

    def test_should_fire_target_never_force_fires_low_weight_tent_or_castle(self):
        # Reproduce 111818 station #4: even if stop_index=4 with only 1 shot fired
        # (remaining_stops_after=1 < remaining_shots=2), tent (W=1) and castle (W=2)
        # must NEVER be force-fired; ONLY weight >= 3 targets (bridge/armor/tank) fire.
        self.assertFalse(should_fire_target('tent', stop_index=4, total_stops=5, shots_fired=1, max_shots=3))
        self.assertFalse(should_fire_target('castle', stop_index=5, total_stops=5, shots_fired=2, max_shots=3))
        self.assertTrue(should_fire_target('bridge', stop_index=4, total_stops=5, shots_fired=1, max_shots=3))
        self.assertTrue(should_fire_target('armored vehicle', stop_index=5, total_stops=5, shots_fired=2, max_shots=3))
        self.assertFalse(should_fire_target('tank', stop_index=5, total_stops=5, shots_fired=2, max_shots=3,
                                            fired_labels=['tank', 'bridge']))

    def test_right_bend_not_locked_to_zero_yaw_by_stray_left_tip(self):
        # Reproduce 111308 r884..r962: on a strong right arc (boundary_bend=+1,
        # strength=0.85, err=+0.32), a stray left tip from an adjacent lane must
        # NEVER trigger the anti-right-swing lock that clamped yaw to 0.0.
        self.controller = ContinuousFollower(speed=.60, path_tracker=CurveTracker('image'))
        self.controller.active = True
        self.controller.state = 'FOLLOW'
        self.controller.total_distance_m = 6.25
        right_arc = frame(
            valid=False, error=.32, heading=.25, curvature=.10, confidence=.88,
            sharp_turn=True, corner_hint=1, boundary_bend=1, boundary_bend_strength=.84,
            centers=(.74, .64, .54), overlay=SimpleNamespace(shape=(360, 640, 3)),
            forward_open=False, junction_left_tip=(.17, .46),
            reason='single-boundary curve: 12/13 rows; crawl only',
        )
        out = None
        for k in range(3):
            out, _ = self.tick(1.08 + k * .06, right_arc, odometry=(6.25 + k * .01, 0., -177.),
                               route_policy='straight_left')
        self.assertEqual(self.controller.state, 'FOLLOW')
        self.assertGreater(out[2], 8.0)


if __name__ == '__main__':
    unittest.main()
